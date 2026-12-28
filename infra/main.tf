# Static hosting for the Palace trainer: a private S3 bucket behind CloudFront.
# No servers; the cost for a low-traffic site is storage plus requests (cents per month).

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
  # Bucket, key and region come from `terraform init -backend-config=backend.hcl`
  # (see README.md; backend.hcl is not committed).
  backend "s3" {}
}

variable "region" {
  description = "Region of the site bucket."
  type        = string
  default     = "eu-west-2"
}

variable "name" {
  description = "Prefix for resource names."
  type        = string
  default     = "palace-trainer"
}

variable "aliases" {
  description = "Custom host names for the site, e.g. [\"palace.example.com\"]. Empty = CloudFront's own address only."
  type        = list(string)
  default     = []
}

variable "acm_certificate_arn" {
  description = "ACM certificate (us-east-1) covering `aliases`. Required when aliases is not empty."
  type        = string
  default     = ""
}

variable "domain" {
  description = "Host name to serve the site on when its DNS is a Route 53 zone in this account, e.g. \"palace.example.com\". Creates the certificate and the DNS records. Leave empty to use `aliases` and `acm_certificate_arn`, or CloudFront's own address."
  type        = string
  default     = ""
}

variable "zone_name" {
  description = "Name of the Route 53 hosted zone that holds `domain`, e.g. \"example.com\"."
  type        = string
  default     = ""
}

provider "aws" {
  region = var.region
}

# CloudFront only accepts certificates from us-east-1.
provider "aws" {
  alias  = "us_east_1"
  region = "us-east-1"
}

locals {
  own_dns = var.domain != ""
  aliases = local.own_dns ? [var.domain] : var.aliases
  cert    = local.own_dns ? aws_acm_certificate_validation.site[0].certificate_arn : var.acm_certificate_arn
}

data "aws_route53_zone" "site" {
  count = local.own_dns ? 1 : 0
  name  = var.zone_name
}

resource "aws_acm_certificate" "site" {
  count             = local.own_dns ? 1 : 0
  provider          = aws.us_east_1
  domain_name       = var.domain
  validation_method = "DNS"
  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_route53_record" "cert" {
  for_each = local.own_dns ? {
    for o in aws_acm_certificate.site[0].domain_validation_options : o.domain_name => o
  } : {}
  zone_id         = data.aws_route53_zone.site[0].zone_id
  name            = each.value.resource_record_name
  type            = each.value.resource_record_type
  records         = [each.value.resource_record_value]
  ttl             = 300
  allow_overwrite = true
}

resource "aws_acm_certificate_validation" "site" {
  count                   = local.own_dns ? 1 : 0
  provider                = aws.us_east_1
  certificate_arn         = aws_acm_certificate.site[0].arn
  validation_record_fqdns = [for r in aws_route53_record.cert : r.fqdn]
}

resource "aws_route53_record" "site" {
  for_each = local.own_dns ? toset(["A", "AAAA"]) : toset([])
  zone_id  = data.aws_route53_zone.site[0].zone_id
  name     = var.domain
  type     = each.key
  alias {
    name                   = aws_cloudfront_distribution.site.domain_name
    zone_id                = aws_cloudfront_distribution.site.hosted_zone_id
    evaluate_target_health = false
  }
}

data "aws_caller_identity" "current" {}

data "aws_cloudfront_cache_policy" "optimised" {
  name = "Managed-CachingOptimized"
}

resource "aws_s3_bucket" "site" {
  bucket = "${var.name}-site-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_public_access_block" "site" {
  bucket                  = aws_s3_bucket.site.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_cloudfront_origin_access_control" "site" {
  name                              = var.name
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

resource "aws_cloudfront_response_headers_policy" "site" {
  name = var.name
  security_headers_config {
    content_type_options {
      override = true
    }
    frame_options {
      frame_option = "DENY"
      override     = true
    }
    referrer_policy {
      referrer_policy = "strict-origin-when-cross-origin"
      override        = true
    }
    strict_transport_security {
      access_control_max_age_sec = 31536000
      override                   = true
    }
  }
}

resource "aws_cloudfront_distribution" "site" {
  enabled             = true
  comment             = var.name
  default_root_object = "index.html"
  price_class         = "PriceClass_100"
  http_version        = "http2and3"
  aliases             = local.aliases

  origin {
    origin_id                = "site"
    domain_name              = aws_s3_bucket.site.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.site.id
  }

  default_cache_behavior {
    target_origin_id           = "site"
    viewer_protocol_policy     = "redirect-to-https"
    allowed_methods            = ["GET", "HEAD"]
    cached_methods             = ["GET", "HEAD"]
    compress                   = true
    cache_policy_id            = data.aws_cloudfront_cache_policy.optimised.id
    response_headers_policy_id = aws_cloudfront_response_headers_policy.site.id
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    cloudfront_default_certificate = length(local.aliases) == 0
    acm_certificate_arn            = length(local.aliases) == 0 ? null : local.cert
    ssl_support_method             = length(local.aliases) == 0 ? null : "sni-only"
    minimum_protocol_version       = length(local.aliases) == 0 ? null : "TLSv1.2_2021"
  }
}

data "aws_iam_policy_document" "site" {
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.site.arn}/*"]
    principals {
      type        = "Service"
      identifiers = ["cloudfront.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "AWS:SourceArn"
      values   = [aws_cloudfront_distribution.site.arn]
    }
  }
}

resource "aws_s3_bucket_policy" "site" {
  bucket = aws_s3_bucket.site.id
  policy = data.aws_iam_policy_document.site.json
}

output "bucket" {
  value = aws_s3_bucket.site.id
}

output "distribution_id" {
  value = aws_cloudfront_distribution.site.id
}

output "url" {
  value = local.own_dns ? "https://${var.domain}" : "https://${aws_cloudfront_distribution.site.domain_name}"
}
