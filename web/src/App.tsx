import { useEffect, useMemo, useState } from 'react';
import { AuditAndEconomics } from './components/AuditAndEconomics';
import { FraudShieldConsole } from './components/FraudShieldConsole';
import {
  ListingWidgetSandbox,
  type LinkedVisionFeatures,
} from './components/ListingWidgetSandbox';
import { warmVisionSession } from './ml/vision';
import { ShelterTwinStudio } from './components/ShelterTwinStudio';
import type {
  AdoptionModelArtifact,
  ArtifactManifest,
  FraudModelArtifact,
  LoadedArtifacts,
  ShelterTwinIndex,
  UnitEconomicsArtifact,
} from './ml/types';

type TabKey = 'studio' | 'widget' | 'fraud' | 'audit';

export function App() {
  const [tab, setTab] = useState<TabKey>('studio');
  const [artifacts, setArtifacts] = useState<LoadedArtifacts | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [linkedVision, setLinkedVision] = useState<LinkedVisionFeatures | null>(null);

  const isEmbedWidget = useMemo(
    () => new URLSearchParams(window.location.search).get('embed') === 'widget',
    []
  );

  const base = import.meta.env.BASE_URL || './';
  const artBase = `${base.endsWith('/') ? base : `${base}/`}artifacts`;

  useEffect(() => {
    let cancelled = false;
    async function loadAll() {
      try {
        const [manifestRes, adoptionRes, fraudRes, twinRes, econRes] = await Promise.all([
          fetch(`${artBase}/manifest.json`),
          fetch(`${artBase}/adoption_risk_model.json`),
          fetch(`${artBase}/fraud_bot_guard.json`),
          fetch(`${artBase}/shelter_twin_index.json`),
          fetch(`${artBase}/unit_economics.json`),
        ]);
        for (const res of [manifestRes, adoptionRes, fraudRes, twinRes, econRes]) {
          if (!res.ok) {
            throw new Error(`Failed to fetch artifact (${res.status}): ${res.url}`);
          }
        }
        const [manifest, adoptionModel, fraudModel, twinIndex, economics] = (await Promise.all([
          manifestRes.json(),
          adoptionRes.json(),
          fraudRes.json(),
          twinRes.json(),
          econRes.json(),
        ])) as [
          ArtifactManifest,
          AdoptionModelArtifact,
          FraudModelArtifact,
          ShelterTwinIndex,
          UnitEconomicsArtifact,
        ];
        if (!cancelled) {
          setArtifacts({ manifest, adoptionModel, fraudModel, twinIndex, economics });
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Unable to load exported ML artifacts.');
        }
      }
    }
    void loadAll();
    return () => {
      cancelled = true;
    };
  }, [artBase]);

  useEffect(() => {
    if (!artifacts || isEmbedWidget) return;
    void warmVisionSession(`${artBase}/pawpularity_multitask.onnx`);
  }, [artifacts, isEmbedWidget, artBase]);

  if (loadError) {
    return (
      <main className="app-shell">
        <div className="alert alert-crimson stack" style={{ gap: 8 }}>
          <strong>Artifact load failed</strong>
          <span>{loadError}</span>
          <span className="small">
            Run <code>uv run python scripts/sync_artifacts.py</code> and refresh.
          </span>
        </div>
      </main>
    );
  }

  if (!artifacts) {
    return (
      <main className="app-shell">
        <div className="panel">Loading verified browser ML artifacts...</div>
      </main>
    );
  }

  if (isEmbedWidget) {
    return <ListingWidgetSandbox adoptionModel={artifacts.adoptionModel} embedOnly />;
  }

  const isSynthetic = artifacts.manifest.artifact_origin === 'smoke_test_synthetic';

  return (
    <main className="app-shell">
      <div
        className={`provenance-bar ${isSynthetic ? 'synthetic' : 'verified'}`}
        role="status"
      >
        <span>
          {isSynthetic
            ? 'Artifact provenance: smoke_test_synthetic (local pipeline verification). Run the public Kaggle GPU notebook to swap in real competition weights.'
            : `Artifact provenance: ${artifacts.manifest.artifact_origin} (SHA256 verified).`}
        </span>
        <span className="hash-short">
          Bundle: {artifacts.manifest.browser_bundle_total_mb.toFixed(2)} MB /{' '}
          {artifacts.manifest.browser_bundle_budget_mb.toFixed(0)} MB
        </span>
      </div>

      <header className="site-header">
        <div className="brand-block">
          <h1>PawTwin AI</h1>
          <p>
            Browser-native rescue micro-funding, calibrated long-stay risk, and Shelter Twin
            matching. Contest entry for PetFinder.my AI Fur Good (not an official PetFinder.my
            service).
          </p>
        </div>
        <div className="runtime-pill">
          <span className="dot-live" />
          <span>On-device WASM · $0.00 inference</span>
        </div>
      </header>

      <nav className="nav-tabs" aria-label="Workspace views">
        <button
          type="button"
          className={`nav-tab${tab === 'studio' ? ' active' : ''}`}
          onClick={() => setTab('studio')}
        >
          Shelter Twin Studio
        </button>
        <button
          type="button"
          className={`nav-tab${tab === 'widget' ? ' active' : ''}`}
          onClick={() => setTab('widget')}
        >
          PetFinder Listing Widget
        </button>
        <button
          type="button"
          className={`nav-tab${tab === 'fraud' ? ' active' : ''}`}
          onClick={() => setTab('fraud')}
        >
          Scam &amp; Bot Shield
        </button>
        <button
          type="button"
          className={`nav-tab${tab === 'audit' ? ' active' : ''}`}
          onClick={() => setTab('audit')}
        >
          Model Audit &amp; Unit Economics
        </button>
      </nav>

      {tab === 'studio' && (
        <ShelterTwinStudio
          artBase={artBase}
          adoptionModel={artifacts.adoptionModel}
          twinIndex={artifacts.twinIndex}
          onnxUrl={`${artBase}/pawpularity_multitask.onnx`}
          normalization={artifacts.manifest.summaries.vision_val.normalization ?? 'minus_one_one'}
          onSendToWidget={(vision) => {
            setLinkedVision(vision);
            setTab('widget');
          }}
        />
      )}
      {tab === 'widget' && (
        <ListingWidgetSandbox
          adoptionModel={artifacts.adoptionModel}
          linkedVision={linkedVision}
          onClearLinkedVision={() => setLinkedVision(null)}
          onnxUrl={`${artBase}/pawpularity_multitask.onnx`}
          normalization={artifacts.manifest.summaries.vision_val.normalization ?? 'minus_one_one'}
        />
      )}
      {tab === 'fraud' && (
        <FraudShieldConsole
          fraudModel={artifacts.fraudModel}
          twinIndex={artifacts.twinIndex}
          onnxUrl={`${artBase}/pawpularity_multitask.onnx`}
          normalization={artifacts.manifest.summaries.vision_val.normalization ?? 'minus_one_one'}
        />
      )}
      {tab === 'audit' && (
        <AuditAndEconomics
          manifest={artifacts.manifest}
          adoptionModel={artifacts.adoptionModel}
          fraudModel={artifacts.fraudModel}
          economics={artifacts.economics}
        />
      )}
    </main>
  );
}
