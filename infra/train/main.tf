# One spot machine that trains a Palace network and then terminates itself.
#
# `terraform apply` with the defaults creates only the free parts (a bucket for
# checkpoints, a role, a firewall group). Nothing that costs money starts until
# `-var launch=true`. The machine has no inbound access, can touch one S3 bucket only,
# and powers off (which terminates it) when training ends or after `max_hours`,
# whichever comes first.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
  backend "s3" {}
}

variable "region" {
  description = "Region to train in (spot prices and instance limits differ by region)."
  type        = string
  default     = "eu-north-1"
}

variable "name" {
  type    = string
  default = "palace-train"
}

variable "launch" {
  description = "Set true to start the training machine. False keeps only the free resources."
  type        = bool
  default     = false
}

variable "instance_type" {
  description = "ARM (Graviton) instance type. c7g.2xlarge = 8 vCPUs."
  type        = string
  default     = "c7g.2xlarge"
}

variable "availability_zone" {
  description = "Zone to launch in. Spot prices differ by zone; pick a cheap one."
  type        = string
  default     = "eu-north-1c"
}

variable "max_spot_price" {
  description = "Highest hourly price in USD to pay. max_spot_price x max_hours is the most one launch can cost in compute."
  type        = string
  default     = "0.10"
}

variable "max_hours" {
  description = "Hard limit on the machine's life, in hours."
  type        = number
  default     = 10
}

variable "train_secs" {
  description = "Total training time of the run in seconds, counted across interruptions. Keep it at least 20 minutes under max_hours for a fresh run."
  type        = number
  default     = 34800
}

variable "repo_url" {
  type    = string
  default = "https://github.com/GEORGE-BOAST/palace-solver.git"
}

variable "git_ref" {
  description = "Commit, tag or branch to build. Must be pushed to repo_url."
  type        = string
  default     = "main"
}

variable "run_name" {
  description = "Folder name for this run's files in the bucket."
  type        = string
  default     = "run1"
}

variable "train_args" {
  description = "Arguments for `palace nn-train`, without --secs, --threads or --out (set here from max_hours and the machine size)."
  type        = string
  default     = "--rules house --players 2 --seed 1 --warm-games 100000 --vs-heuristic 0.5 --lr 2e-4 --lr-end 2e-5 --eval-every 250000 --log-secs 600"
}

variable "command" {
  description = "If set, run `palace <command>` once in place of training (for example an nn-study); its output goes to train.log in the run's folder."
  type        = string
  default     = ""
}

provider "aws" {
  region = var.region
}

data "aws_caller_identity" "current" {}

data "aws_ssm_parameter" "ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64"
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnet" "default" {
  vpc_id            = data.aws_vpc.default.id
  availability_zone = var.availability_zone
  default_for_az    = true
}

resource "aws_s3_bucket" "runs" {
  bucket        = "${var.name}-${data.aws_caller_identity.current.account_id}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "runs" {
  bucket                  = aws_s3_bucket.runs.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "runs" {
  bucket = aws_s3_bucket.runs.id
  rule {
    id     = "expire"
    status = "Enabled"
    filter {}
    expiration {
      days = 30
    }
  }
}

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "runs" {
  statement {
    actions   = ["s3:PutObject", "s3:GetObject"]
    resources = ["${aws_s3_bucket.runs.arn}/*"]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.runs.arn]
  }
}

resource "aws_iam_role" "train" {
  name               = var.name
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

resource "aws_iam_role_policy" "runs" {
  name   = "runs-bucket"
  role   = aws_iam_role.train.id
  policy = data.aws_iam_policy_document.runs.json
}

# Lets you open a shell on the machine from the AWS console (Systems Manager) without
# opening any port.
resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.train.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "train" {
  name = var.name
  role = aws_iam_role.train.name
}

resource "aws_security_group" "train" {
  name        = var.name
  description = "Palace training: outbound only"
  vpc_id      = data.aws_vpc.default.id
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "train" {
  count                       = var.launch ? 1 : 0
  ami                         = data.aws_ssm_parameter.ami.value
  instance_type               = var.instance_type
  subnet_id                   = data.aws_subnet.default.id
  vpc_security_group_ids      = [aws_security_group.train.id]
  iam_instance_profile        = aws_iam_instance_profile.train.name
  associate_public_ip_address = true
  user_data_replace_on_change = true

  # A one-time spot instance terminates when it powers off; AWS does not allow the
  # shutdown behaviour to be set on spot instances.
  instance_market_options {
    market_type = "spot"
    spot_options {
      max_price                      = var.max_spot_price
      spot_instance_type             = "one-time"
      instance_interruption_behavior = "terminate"
    }
  }

  metadata_options {
    http_tokens = "required"
  }

  root_block_device {
    volume_size = 20
    volume_type = "gp3"
  }

  user_data = templatefile("${path.module}/train.sh.tftpl", {
    bucket     = aws_s3_bucket.runs.id
    run_name   = var.run_name
    repo_url   = var.repo_url
    git_ref    = var.git_ref
    train_args = var.train_args
    command    = var.command
    max_hours  = var.max_hours
    train_secs = var.train_secs
  })

  tags = {
    Name = "${var.name}-${var.run_name}"
  }

  lifecycle {
    # A newer AMI must not replace a machine in the middle of a run.
    ignore_changes = [ami]
  }
}

output "bucket" {
  value = aws_s3_bucket.runs.id
}

output "instance_id" {
  value = var.launch ? aws_instance.train[0].id : "not launched"
}

output "max_compute_cost_usd" {
  description = "The most one launch can cost in compute (storage and data transfer are cents on top)."
  value       = tonumber(var.max_spot_price) * var.max_hours
}
