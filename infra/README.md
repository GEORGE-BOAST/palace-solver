# Hosting

The trainer is a static site: a private S3 bucket served through CloudFront. There is no
server, so a low-traffic site costs cents per month.

```bash
# once: a bucket for Terraform state, and a backend.hcl naming it (not committed)
#   bucket = "<your state bucket>"
#   key    = "site.tfstate"
#   region = "<its region>"
terraform init -backend-config=backend.hcl
terraform apply

# every release
./deploy.sh
```

To serve it on your own host name:

- DNS in a Route 53 zone in the same account: set `domain` and `zone_name` (for example
  in a `terraform.tfvars`, not committed). Terraform then requests the certificate,
  validates it and creates the DNS records.
- DNS anywhere else: request an ACM certificate in `us-east-1` yourself, set `aliases`
  and `acm_certificate_arn`, and point a DNS record at the distribution.
