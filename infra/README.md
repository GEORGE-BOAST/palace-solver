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

To serve it on your own host name, request an ACM certificate for it in `us-east-1`, then
set `aliases` and `acm_certificate_arn` (for example in a `terraform.tfvars`, not
committed) and point a DNS record at the distribution.
