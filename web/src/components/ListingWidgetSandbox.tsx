import { useEffect, useMemo, useRef, useState } from 'react';
import {
  extractAdoptionFeaturesForModel,
  parseEmbedPetParams,
  predictAdoptionFromJson,
  scoreTfidfText,
} from '../ml/lgbm';
import { runVisionInference } from '../ml/vision';
import type { AdoptionInput, AdoptionModelArtifact, ShelterTwinIndex } from '../ml/types';

export interface LinkedVisionFeatures {
  pawpularity: number;
  blurProb: number;
  eyesProb: number;
  faceProb: number;
  photoAmt?: number;
  previewUrl?: string;
}

interface ListingWidgetSandboxProps {
  adoptionModel: AdoptionModelArtifact;
  embedOnly?: boolean;
  linkedVision?: LinkedVisionFeatures | null;
  onClearLinkedVision?: () => void;
  onnxUrl?: string;
  normalization?: 'imagenet' | 'minus_one_one';
}

const DEFAULT_PET: AdoptionInput = {
  Type: 1,
  Age: 42,
  Breed1: 307,
  Breed2: 0,
  Gender: 2,
  Color1: 2,
  MaturitySize: 2,
  FurLength: 1,
  Vaccinated: 2,
  Dewormed: 2,
  Sterilized: 2,
  Health: 2,
  Quantity: 1,
  Fee: 50,
  PhotoAmt: 1,
  VideoAmt: 0,
  Description: 'Urgent vet medical care needed for rescued stray waiting over 3 months.',
};

const EMPTY_INDEX: ShelterTwinIndex = {
  schema_version: '1.0',
  artifact_origin: 'empty',
  embedding_dim: 128,
  quantization: 'symmetric_int8',
  count: 0,
  pets: [],
};

export function ListingWidgetSandbox({
  adoptionModel,
  embedOnly = false,
  linkedVision = null,
  onClearLinkedVision,
  onnxUrl,
  normalization = 'minus_one_one',
}: ListingWidgetSandboxProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const initialParsed = useMemo(
    () =>
      parseEmbedPetParams(
        typeof window !== 'undefined' ? window.location.search : '',
        DEFAULT_PET
      ),
    []
  );
  const [pet, setPet] = useState<AdoptionInput>(initialParsed.pet);
  const embedPetName = initialParsed.petName;
  const [pledgedRm, setPledgedRm] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const [localScoring, setLocalScoring] = useState(false);
  const [localVisionNote, setLocalVisionNote] = useState<string | null>(null);

  useEffect(() => {
    if (!linkedVision) return;
    setPet((prev) => ({
      ...prev,
      PhotoAmt: linkedVision.photoAmt ?? prev.PhotoAmt,
      vision_pawpularity: linkedVision.pawpularity,
      vision_blur_prob: linkedVision.blurProb,
      vision_eyes_prob: linkedVision.eyesProb,
      vision_face_prob: linkedVision.faceProb,
    }));
    setLocalVisionNote(
      `Linked #1 Hero photo from Studio (Pawpularity ${linkedVision.pawpularity.toFixed(1)}).`
    );
  }, [linkedVision]);

  const isMultimodal = adoptionModel.feature_names.length > 23;
  const tfidfScore = useMemo(
    () => (adoptionModel.tfidf_model ? scoreTfidfText(pet.Description, adoptionModel.tfidf_model) : null),
    [adoptionModel.tfidf_model, pet.Description]
  );

  const prediction = useMemo(() => {
    const feats = extractAdoptionFeaturesForModel(pet, adoptionModel);
    return predictAdoptionFromJson(adoptionModel, feats);
  }, [adoptionModel, pet]);

  const riskPct = prediction.calibratedProb * 100;
  const urgencyLabel =
    riskPct >= 55 ? 'High wait risk' : riskPct >= 30 ? 'Moderate wait risk' : 'Likely fast adoption';
  const urgencyBadge =
    riskPct >= 55 ? 'badge-crimson' : riskPct >= 30 ? 'badge-amber' : 'badge-pine';

  const milestoneRows = useMemo(
    () =>
      adoptionModel.aipw_uplift.filter((u) =>
        ['sterilized_yes', 'vaccinated_yes', 'dewormed_yes'].includes(u.intervention)
      ),
    [adoptionModel]
  );

  const scoreDirectPhoto = async (file: File) => {
    if (!onnxUrl || !file.type.startsWith('image/')) return;
    setLocalScoring(true);
    setLocalVisionNote('Scoring uploaded photo locally with ONNX...');
    try {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.crossOrigin = 'anonymous';
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('Could not decode image.'));
        img.src = url;
      });
      const analysis = await runVisionInference(img, EMPTY_INDEX, onnxUrl, normalization);
      const byName = (name: string, fb: number) =>
        analysis.traits.find((t) => t.name === name)?.probability ?? fb;
      setPet((prev) => ({
        ...prev,
        PhotoAmt: Math.max(1, prev.PhotoAmt),
        vision_pawpularity: analysis.pawpularity,
        vision_blur_prob: byName('Blur', 0.05),
        vision_eyes_prob: byName('Eyes', 0.75),
        vision_face_prob: byName('Face', 0.85),
      }));
      setLocalVisionNote(
        `Scored locally (${analysis.inferenceMs.toFixed(0)} ms): Pawpularity ${analysis.pawpularity.toFixed(1)}, Eyes ${Math.round(byName('Eyes', 0) * 100)}%, Face ${Math.round(byName('Face', 0) * 100)}%.`
      );
    } catch (err) {
      setLocalVisionNote(err instanceof Error ? err.message : 'Local photo scoring failed.');
    } finally {
      setLocalScoring(false);
    }
  };

  const embedQuery = new URLSearchParams({
    embed: 'widget',
    type: pet.Type === 2 ? 'cat' : 'dog',
    age: String(pet.Age),
    color: String(pet.Color1 ?? 2),
    sterilized: String(pet.Sterilized),
    vaccinated: String(pet.Vaccinated),
    dewormed: String(pet.Dewormed),
    health: String(pet.Health),
    fee: String(pet.Fee),
    photos: String(pet.PhotoAmt),
  }).toString();

  const embedSnippet = `<iframe
  src="${typeof window !== 'undefined' ? window.location.origin + window.location.pathname : 'https://example.github.io/petfinder-ai-fur-good/'}?${embedQuery}"
  title="PawTwin AI Care-Funding Bar"
  style="width:100%;max-width:720px;height:210px;border:0;border-radius:10px;"
  loading="lazy"
></iframe>`;

  const widgetBar = (
    <div className="widget-bar stack" style={{ gap: 12 }}>
      <div className="row-between">
        <div>
          <strong style={{ fontFamily: 'var(--font-serif)', fontSize: 20 }}>
            Care micro-sponsorship bar
          </strong>
          <p className="small muted">
            Model 1 calibrated P(&gt;100 days unadopted): <strong>{riskPct.toFixed(1)}%</strong> (raw{' '}
            {(prediction.rawProb * 100).toFixed(1)}%)
          </p>
        </div>
        <span className={`badge ${urgencyBadge}`}>{urgencyLabel}</span>
      </div>

      <div className="bar-track" style={{ height: 10 }}>
        <div
          className={`bar-fill${riskPct >= 55 ? ' crimson' : riskPct >= 30 ? ' amber' : ''}`}
          style={{ width: `${Math.min(100, Math.round(riskPct))}%` }}
        />
      </div>

      <div className="row">
        {milestoneRows.map((m) => {
          const reductionLabel =
            m.risk_reduction === null
              ? 'Est. overlap limited'
              : `${m.risk_reduction >= 0 ? '-' : '+'}${Math.abs(m.risk_reduction * 100).toFixed(1)} pp wait risk`;
          return (
            <button
              key={m.intervention}
              type="button"
              className="btn btn-outline"
              style={{ textAlign: 'left', padding: '8px 12px' }}
              onClick={() => setPledgedRm(m.estimated_cost_rm)}
            >
              <div style={{ fontWeight: 600 }}>
                {m.label} · RM {m.estimated_cost_rm}
              </div>
              <div className="small muted" style={{ fontWeight: 400 }}>
                {reductionLabel}
              </div>
            </button>
          );
        })}
      </div>

      {pledgedRm !== null && (
        <div className="alert alert-pine small">
          Simulated pledge recorded: RM {pledgedRm}. Zero real charges processed.
        </div>
      )}
    </div>
  );

  if (embedOnly) {
    return (
      <div className="embed-shell stack">
        {embedPetName && (
          <p className="small muted">
            <strong>{embedPetName}</strong> ({pet.Type === 2 ? 'Cat' : 'Dog'}, {pet.Age} months)
          </p>
        )}
        {widgetBar}
        <p className="small muted">
          Sandbox embed mode (synthetic/starter data only; zero calls to live PetFinder.my).
        </p>
      </div>
    );
  }

  return (
    <div className="grid-2">
      <section className="panel stack" aria-label="Synthetic listing controls">
        <div>
          <h2 className="section-title">PetFinder listing sandbox</h2>
          <p className="muted" style={{ marginTop: 6 }}>
            Edit a synthetic listing profile to watch Model 1 (pure-JSON LightGBM + isotonic
            calibrator) recompute long-stay risk and care milestones with zero backend calls.
          </p>
        </div>

        <div className="panel-tint stack" style={{ gap: 8 }}>
          <div className="row-between">
            <span className="small" style={{ fontWeight: 600 }}>
              Multimodal feature status
            </span>
            <span className={`badge ${isMultimodal ? 'badge-pine' : 'badge-amber'}`}>
              {isMultimodal
                ? `${adoptionModel.feature_names.length}-feat Multimodal (Tabular + TF-IDF + Vision)`
                : '23-feat v1 Tabular (upgrade ready for v2 weights)'}
            </span>
          </div>
          {tfidfScore !== null && (
            <p className="small muted">
              Live 400-term TF-IDF description log-odds:{' '}
              <strong>{tfidfScore >= 0 ? '+' : ''}{tfidfScore.toFixed(3)}</strong>
            </p>
          )}
          {pet.vision_pawpularity !== undefined ? (
            <div className="row-between small muted">
              <span>
                Linked ONNX Vision: Pawpularity{' '}
                <strong>{pet.vision_pawpularity.toFixed(1)}</strong> · Eyes{' '}
                {Math.round((pet.vision_eyes_prob ?? 0) * 100)}% · Face{' '}
                {Math.round((pet.vision_face_prob ?? 0) * 100)}% · Blur{' '}
                {Math.round((pet.vision_blur_prob ?? 0) * 100)}%
              </span>
              <button
                type="button"
                className="btn btn-outline"
                style={{ padding: '4px 10px', fontSize: 12 }}
                onClick={() => {
                  setPet((prev) => ({
                    ...prev,
                    vision_pawpularity: undefined,
                    vision_blur_prob: undefined,
                    vision_eyes_prob: undefined,
                    vision_face_prob: undefined,
                  }));
                  setLocalVisionNote(null);
                  onClearLinkedVision?.();
                }}
              >
                Clear
              </button>
            </div>
          ) : (
            <p className="small muted">
              No live photo linked yet. Upload below or send a #1 Hero photo from Rescuer Mode.
            </p>
          )}
          {onnxUrl && (
            <div className="row">
              <input
                ref={fileRef}
                type="file"
                accept="image/*"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void scoreDirectPhoto(f);
                }}
              />
              <button
                type="button"
                className="btn btn-outline"
                disabled={localScoring}
                style={{ padding: '6px 12px', fontSize: 13 }}
                onClick={() => fileRef.current?.click()}
              >
                {localScoring ? 'Scoring...' : 'Score a photo directly here'}
              </button>
              {localVisionNote && <span className="small muted">{localVisionNote}</span>}
            </div>
          )}
        </div>

        <div className="field-grid">
          <div className="field">
            <label htmlFor="pet-type">Species</label>
            <select
              id="pet-type"
              value={pet.Type}
              onChange={(e) => setPet({ ...pet, Type: Number(e.target.value) })}
            >
              <option value={1}>Dog</option>
              <option value={2}>Cat</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-age">Age (months)</label>
            <input
              id="pet-age"
              type="number"
              min={1}
              max={240}
              value={pet.Age}
              onChange={(e) => setPet({ ...pet, Age: Number(e.target.value) || 0 })}
            />
          </div>
          <div className="field">
            <label htmlFor="pet-color">Color / coat</label>
            <select
              id="pet-color"
              value={pet.Color1 ?? 2}
              onChange={(e) => setPet({ ...pet, Color1: Number(e.target.value) })}
            >
              <option value={1}>Black</option>
              <option value={2}>Brown</option>
              <option value={3}>Golden</option>
              <option value={4}>Yellow</option>
              <option value={5}>Cream</option>
              <option value={6}>Gray</option>
              <option value={7}>White</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-sterilized">Sterilized</label>
            <select
              id="pet-sterilized"
              value={pet.Sterilized}
              onChange={(e) => setPet({ ...pet, Sterilized: Number(e.target.value) })}
            >
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-vaccinated">Vaccinated</label>
            <select
              id="pet-vaccinated"
              value={pet.Vaccinated}
              onChange={(e) => setPet({ ...pet, Vaccinated: Number(e.target.value) })}
            >
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-dewormed">Dewormed</label>
            <select
              id="pet-dewormed"
              value={pet.Dewormed}
              onChange={(e) => setPet({ ...pet, Dewormed: Number(e.target.value) })}
            >
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-health">Health status</label>
            <select
              id="pet-health"
              value={pet.Health}
              onChange={(e) => setPet({ ...pet, Health: Number(e.target.value) })}
            >
              <option value={1}>Healthy</option>
              <option value={2}>Minor injury</option>
              <option value={3}>Serious injury</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-fee">Adoption fee (RM)</label>
            <input
              id="pet-fee"
              type="number"
              min={0}
              max={1000}
              value={pet.Fee}
              onChange={(e) => setPet({ ...pet, Fee: Number(e.target.value) || 0 })}
            />
          </div>
          <div className="field">
            <label htmlFor="pet-photos">Uploaded photo count</label>
            <input
              id="pet-photos"
              type="number"
              min={0}
              max={20}
              value={pet.PhotoAmt}
              onChange={(e) => setPet({ ...pet, PhotoAmt: Number(e.target.value) || 0 })}
            />
          </div>
        </div>

        <div className="field">
          <label htmlFor="pet-desc">Rescue description</label>
          <textarea
            id="pet-desc"
            value={pet.Description}
            onChange={(e) => setPet({ ...pet, Description: e.target.value })}
          />
        </div>
      </section>

      <section className="panel stack" aria-label="Embedded widget preview">
        <div className="row-between">
          <span className="subsection-title">Drop-in footer widget preview</span>
          <span className="badge badge-pine">Simulated harness · Zero scraping</span>
        </div>

        <div className="panel-tint stack" style={{ gap: 10 }}>
          <div style={{ fontFamily: 'var(--font-serif)', fontSize: 22 }}>
            {pet.Type === 1 ? 'Mixed-Breed Dog' : 'Domestic Rescue Cat'} ({pet.Age} months)
          </div>
          <p className="muted small">{pet.Description || 'No description provided yet.'}</p>
          {widgetBar}
        </div>

        <div className="stack" style={{ gap: 8 }}>
          <div className="row-between">
            <span className="subsection-title">Embed snippet for PetFinder.my</span>
            <button
              type="button"
              className="btn btn-outline"
              onClick={() => {
                void navigator.clipboard?.writeText(embedSnippet);
                setCopied(true);
                setTimeout(() => setCopied(false), 1800);
              }}
            >
              {copied ? 'Copied' : 'Copy snippet'}
            </button>
          </div>
          <pre className="code-block">{embedSnippet}</pre>
          <p className="small muted">
            Note: AIPW uplift figures are observational estimates grouped by RescuerID; shelter
            capacity and baseline health can still confound non-randomized treatments.
          </p>
        </div>
      </section>
    </div>
  );
}
