export interface LgbmTreeNode {
  leaf_value?: number;
  split_feature?: number;
  threshold?: number | string;
  decision_type?: string;
  default_left?: boolean;
  left_child?: LgbmTreeNode;
  right_child?: LgbmTreeNode;
}

export interface LgbmTreeInfo {
  tree_index: number;
  tree_structure: LgbmTreeNode;
}

export interface BinaryMetrics {
  roc_auc: number;
  pr_auc: number;
  brier_score?: number;
  ece_10bin?: number;
  recall_at_1pct_fpr?: number;
  precision_at_10pct?: number;
}

export interface AipwUpliftItem {
  intervention: string;
  label: string;
  treated_rate: number;
  estimated_cost_rm: number;
  risk_reduction: number | null;
  ci95_low: number | null;
  ci95_high: number | null;
  risk_reduction_per_10_rm: number | null;
  confounding_note: string;
}

export interface TfidfModelSpec {
  vocab: Record<string, number>;
  idf: number[];
  weights: number[];
  bias: number;
  sublinear_tf: boolean;
}

export interface AdoptionModelArtifact {
  schema_version: string;
  artifact_origin: 'smoke_test_synthetic' | 'kaggle_trained' | string;
  model_name: string;
  target_definition: string;
  n_rows: number;
  n_unique_rescuers: number;
  positive_rate: number;
  feature_names: string[];
  tfidf_model?: TfidfModelSpec;
  trees: LgbmTreeInfo[];
  calibrator: {
    x_thresholds: number[];
    y_thresholds: number[];
  };
  cv_metrics: {
    cv_scheme: string;
    dummy: BinaryMetrics;
    logistic_regression: BinaryMetrics;
    lightgbm_raw: BinaryMetrics;
    lightgbm_isotonic_calibrated: BinaryMetrics;
    naive_leaky_stratified_auc: number;
    rescuer_leakage_inflation: number;
    qwk_5class_adoption_speed?: number;
    modality_ablation?: Record<string, BinaryMetrics>;
  };
  aipw_uplift: AipwUpliftItem[];
}

export interface FraudModelArtifact {
  schema_version: string;
  artifact_origin: string;
  model_name: string;
  visual_benchmark_source?: string;
  feature_names: string[];
  thresholds: {
    challenge_soft: number;
    block_1pct_fpr: number;
  };
  trees: LgbmTreeInfo[];
  cv_metrics: {
    logistic_regression: BinaryMetrics;
    lightgbm_combined: BinaryMetrics;
    ablation_visual_dedup_only: { roc_auc: number; recall_at_1pct_fpr: number };
    ablation_behavioral_only: { roc_auc: number; recall_at_1pct_fpr: number };
    evasion_stress_test?: {
      slow_bot_recall_without_pow: number;
      slow_bot_recall_with_pow: number;
    };
  };
}

export interface ShelterTwinRecord {
  pet_id: string;
  name: string;
  species: 'Dog' | 'Cat';
  age_months: number;
  vaccinated: boolean;
  dewormed: boolean;
  sterilized: boolean;
  long_stay_risk: number;
  milestone_label: string;
  milestone_rm: number;
  dhash64: string;
  emb_scale: number;
  emb_int8: number[];
  thumb_file?: string | null;
  credit?: string | null;
}

export interface ShelterTwinIndex {
  schema_version: string;
  artifact_origin: string;
  embedding_dim: number;
  quantization: string;
  count: number;
  pets: ShelterTwinRecord[];
}

export interface UnitEconomicsArtifact {
  schema_version: string;
  artifact_origin: string;
  architecture: string;
  monthly_cost_per_1k_mau_usd: {
    browser_inference_usd: number;
    static_asset_cdn_usd: number;
    edge_rate_limit_kv_reserve_usd: number;
    total_usd: number;
    typical_llm_api_competitor_usd: number;
    cost_reduction_factor: number;
  };
  payment_rails: Array<{
    rail: string;
    fee_pct: number;
    fixed_rm: number;
  }>;
  scenarios_per_1k_mau: Array<{
    scenario: string;
    donor_conversion_rate: number;
    avg_donation_usd: number;
    gross_raised_per_1k_mau_usd: number;
    infra_plus_inference_cost_usd: number;
    net_after_infra_duitnow_ngo_usd: number;
    net_after_infra_stripe_my_usd: number;
    margin_pct_duitnow_ngo: number;
  }>;
}

export interface ArtifactManifest {
  schema_version: string;
  artifact_origin: string;
  browser_bundle_total_mb: number;
  browser_bundle_budget_mb: number;
  artifacts: Record<
    string,
    {
      size_bytes: number;
      size_mb: number;
      sha256: string;
    }
  >;
  summaries: {
    adoption_cv: AdoptionModelArtifact['cv_metrics'];
    vision_val: {
      normalization?: 'imagenet' | 'minus_one_one';
      distilled_from_teacher?: boolean;
      backbone: string;
      onnx_file: string;
      onnx_size_mb: number;
      cpu_single_image_latency_ms: number;
      n_images: number;
      n_phash_clusters: number;
      cv_scheme: string;
      val_metrics: {
        mean_baseline_rmse: number;
        ridge_on_oracle_traits_rmse: number;
        teacher_convnext_rmse?: number;
        onnx_cnn_rmse: number;
        traits_macro_roc_auc: number;
        pet_ood_roc_auc: number;
      };
    };
    shelter_twin_count: number;
    fraud_cv: FraudModelArtifact['cv_metrics'];
    unit_economics_per_1k_mau: UnitEconomicsArtifact['monthly_cost_per_1k_mau_usd'];
  };
}

export interface AdoptionInput {
  Type: number;
  Age: number;
  Breed1: number;
  Breed2: number;
  Gender: number;
  Color1?: number;
  MaturitySize: number;
  FurLength: number;
  Vaccinated: number;
  Dewormed: number;
  Sterilized: number;
  Health: number;
  Quantity: number;
  Fee: number;
  PhotoAmt: number;
  VideoAmt: number;
  Description: string;
  vision_pawpularity?: number;
  vision_blur_prob?: number;
  vision_eyes_prob?: number;
  vision_face_prob?: number;
}

export interface LoadedArtifacts {
  manifest: ArtifactManifest;
  adoptionModel: AdoptionModelArtifact;
  fraudModel: FraudModelArtifact;
  twinIndex: ShelterTwinIndex;
  economics: UnitEconomicsArtifact;
}
