output "service_uri" {
  description = "Cloud Run URI of the synthetic Grocery & Meal Prep Agent runtime."
  value       = google_cloud_run_v2_service.agent_runtime.uri
}

output "service_account_email" {
  description = "Least-privilege runtime service account email."
  value       = google_service_account.agent_runtime.email
}

output "state_bucket_name" {
  description = "Cloud Storage bucket provisioned for synthetic state and artifacts."
  value       = google_storage_bucket.agent_state.name
}

output "runtime_config_summary" {
  description = "Non-sensitive synthetic runtime configuration summary."
  value = {
    environment     = var.environment
    region          = var.region
    storage_backend = var.storage_backend
    fast_model      = var.gemini_fast_model
    standard_model  = var.gemini_model
    pro_model       = var.gemini_pro_model
  }
}
