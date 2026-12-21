# Lets the .github/workflows/site.yml workflow start/stop/update the instance
# via GitHub's OIDC tokens - no long-lived AWS keys stored in GitHub.

resource "aws_iam_openid_connect_provider" "github" {
  count          = var.github_actions_repo == "" ? 0 : 1
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
  tags           = { Project = var.project_tag }
}

resource "aws_iam_role" "github_actions" {
  count = var.github_actions_repo == "" ? 0 : 1
  name  = "${var.project_tag}-github-actions"

  # Only workflow runs on the given branch of the given repo can assume this.
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = aws_iam_openid_connect_provider.github[0].arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com"
          "token.actions.githubusercontent.com:sub" = "repo:${var.github_actions_repo}:ref:refs/heads/${var.github_actions_branch}"
        }
      }
    }]
  })

  tags = { Project = var.project_tag }
}

# Same permissions as the human operator: start/stop/SSM on Project-tagged instances.
resource "aws_iam_role_policy" "github_actions" {
  count  = var.github_actions_repo == "" ? 0 : 1
  name   = "${var.project_tag}-github-actions"
  role   = aws_iam_role.github_actions[0].id
  policy = data.aws_iam_policy_document.operator.json
}
