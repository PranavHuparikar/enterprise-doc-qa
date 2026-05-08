resource "aws_secretsmanager_secret" "app_secrets" {
  name                    = "enterprise-doc-qa/prod"
  description             = "API keys for enterprise-doc-qa production deployment"
  recovery_window_in_days = 7
  tags                    = local.common_tags
}

resource "aws_secretsmanager_secret_version" "app_secrets" {
  secret_id = aws_secretsmanager_secret.app_secrets.id
  secret_string = jsonencode({
    OPENAI_API_KEY   = var.openai_api_key
    PINECONE_API_KEY = var.pinecone_api_key
    API_KEY          = var.app_api_key
  })
}
