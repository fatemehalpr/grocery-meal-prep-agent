variable "project_id" {
  description = "Synthetic GCP project ID for the Grocery & Meal Prep Agent runtime."
  type        = string
  default     = "synthetic-meal-prep-dev"
}

variable "region" {
  description = "GCP region for synthetic runtime and state storage resources."
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Deployment environment label (dev, staging, or prod)."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod."
  }
}

variable "service_name" {
  description = "Cloud Run service name for the synthetic ADK agent runtime."
  type        = string
  default     = "grocery-meal-prep-agent"
}

variable "container_image" {
  description = "Synthetic container image URI for the FastAPI ADK Agent Runtime."
  type        = string
  default     = "us-central1-docker.pkg.dev/synthetic-meal-prep-dev/agents/grocery-meal-prep-agent:latest"
}

variable "gemini_fast_model" {
  description = "Lightweight Gemini model tier for coordinator routing."
  type        = string
  default     = "gemini-2.5-flash-lite"
}

variable "gemini_model" {
  description = "Standard Gemini model tier for specialist agents."
  type        = string
  default     = "gemini-2.5-flash"
}

variable "gemini_pro_model" {
  description = "Escalated Gemini model tier for multi-constraint meal/budget planning."
  type        = string
  default     = "gemini-2.5-pro"
}

variable "storage_backend" {
  description = "Synthetic runtime storage backend (memory or sqlite)."
  type        = string
  default     = "sqlite"

  validation {
    condition     = contains(["memory", "sqlite"], var.storage_backend)
    error_message = "storage_backend must be either 'memory' or 'sqlite'."
  }
}

variable "enable_telemetry" {
  description = "Enable OpenTelemetry Cloud Trace export on the synthetic runtime."
  type        = bool
  default     = true
}
