output "cluster_name" {
  value = aws_eks_cluster.main.name
}

output "cluster_endpoint" {
  value = aws_eks_cluster.main.endpoint
}

output "cluster_region" {
  value = var.aws_region
}

output "ecr_api_url" {
  value = aws_ecr_repository.api.repository_url
}

output "ecr_ui_url" {
  value = aws_ecr_repository.ui.repository_url
}

output "eso_irsa_role_arn" {
  value       = aws_iam_role.eso_irsa.arn
  description = "Annotate the ESO ServiceAccount with this ARN"
}

output "github_actions_role_arn" {
  value       = aws_iam_role.github_actions.arn
  description = "Set as AWS_ROLE_ARN in GitHub Actions secrets"
}

output "kubeconfig_command" {
  value = "aws eks update-kubeconfig --region ${var.aws_region} --name ${aws_eks_cluster.main.name}"
}
