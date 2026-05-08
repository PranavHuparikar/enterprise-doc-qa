variable "aws_region" {
  description = "AWS region"
  type        = string
  default     = "us-east-1"
}

variable "cluster_name" {
  description = "EKS cluster name"
  type        = string
  default     = "enterprise-doc-qa"
}

variable "cluster_version" {
  description = "Kubernetes version"
  type        = string
  default     = "1.30"
}

variable "node_instance_type" {
  description = "EC2 instance type for worker nodes (needs >=4GB RAM for BGE-M3 model)"
  type        = string
  default     = "t3.large"
}

variable "node_min" {
  type    = number
  default = 2
}

variable "node_max" {
  type    = number
  default = 6
}

variable "node_desired" {
  type    = number
  default = 2
}

variable "openai_api_key" {
  description = "OpenAI API key — stored in AWS Secrets Manager, never in state"
  type        = string
  sensitive   = true
}

variable "pinecone_api_key" {
  description = "Pinecone API key — stored in AWS Secrets Manager"
  type        = string
  sensitive   = true
}

variable "app_api_key" {
  description = "API key for the app's /query endpoint (leave empty to disable auth)"
  type        = string
  sensitive   = true
  default     = ""
}

variable "ecr_api_repo_name" {
  type    = string
  default = "enterprise-doc-qa-api"
}

variable "ecr_ui_repo_name" {
  type    = string
  default = "enterprise-doc-qa-ui"
}
