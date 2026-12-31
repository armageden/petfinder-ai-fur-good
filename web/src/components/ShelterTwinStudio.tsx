import { useEffect, useRef, useState } from 'react';
import {
  downloadCanvasPng,
  renderTwinImpactCard,
} from '../ml/twinCard';
import {
  runVisionInference,
  sanitizePetName,
  type RankedShelterTwin,
  type VisionAnalysisResult,
} from '../ml/vision';
import type { ShelterTwinIndex } from '../ml/types';

interface ShelterTwinStudioProps {
  twinIndex: ShelterTwinIndex;
  onnxUrl: string;
  normalization?: 'imagenet' | 'minus_one_one';
}

const PRESET_AMOUNTS = [
  { rm: 15, label: 'Deworming Care Pack' },
  { rm: 30, label: 'Vaccination Boost' },
  { rm: 60, label: 'Sterilization Sponsorship' },
];

export function ShelterTwinStudio({ twinIndex, onnxUrl, normalization = 'minus_one_one' }: ShelterTwinStudioProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cardCanvasRef = useRef<HTMLCanvasElement>(null);

  const [imgSrc, setImgSrc] = useState<string | null>(null);
  const [loadedImg, setLoadedImg] = useState<HTMLImageElement | null>(null);
  const [donorPetName, setDonorPetName] = useState('Milo');
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VisionAnalysisResult | null>(null);
  const [selectedTwin, setSelectedTwin] = useState<RankedShelterTwin | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const [checkoutOpen, setCheckoutOpen] = useState(false);
  const [checkoutAmount, setCheckoutAmount] = useState(30);
  const [checkoutRail, setCheckoutRail] = useState<'duitnow' | 'stripe'>('duitnow');
  const [receiptCode, setReceiptCode] = useState<string | null>(null);

  const base = import.meta.env.BASE_URL || './';
  const sampleUrl = (name: string) => `${base.endsWith('/') ? base : `${base}/`}samples/${name}`;

  const analyzeImageUrl = async (url: string, labelName?: string) => {
    setError(null);
    setReceiptCode(null);
    setImgSrc(url);
    if (labelName) setDonorPetName(labelName);
    setAnalyzing(true);
    try {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('Could not decode the selected image file.'));
        img.src = url;
      });
      setLoadedImg(img);
      const analysis = await runVisionInference(img, twinIndex, onnxUrl, normalization);
      setResult(analysis);
      setSelectedTwin(analysis.topTwins[0] ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Vision inference failed.');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleFile = (file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('Upload a JPG, PNG, or WebP image file.');
      return;
    }
    const objUrl = URL.createObjectURL(file);
    void analyzeImageUrl(objUrl);
  };

  useEffect(() => {
    if (receiptCode && loadedImg && selectedTwin && cardCanvasRef.current) {
      const milestone =
        PRESET_AMOUNTS.find((m) => m.rm === checkoutAmount)?.label ??
        selectedTwin.pet.milestone_label;
      renderTwinImpactCard(cardCanvasRef.current, {
        userImg: loadedImg,
        twin: selectedTwin.pet,
        donorPetName: donorPetName.trim() || 'Your Pet',
        amountRm: checkoutAmount,
        milestoneLabel: milestone,
        receiptCode,
      });
    }
  }, [receiptCode, loadedImg, selectedTwin, checkoutAmount, donorPetName]);

  const confirmSimulatedCheckout = () => {
    const code = Math.random().toString(36).slice(2, 8).toUpperCase();
    setReceiptCode(code);
    setCheckoutOpen(false);
  };

  const lowestTraits = result
    ? [...result.traits].sort((a, b) => a.probability - b.probability).slice(0, 2)
    : [];

  return (
    <div className="stack">
      <div className="grid-2">
        <section className="panel stack" aria-label="Upload pet photo">
          <div>
            <h2 className="section-title">Rescue Twin Studio</h2>
            <p className="muted" style={{ marginTop: 6 }}>
              Upload a pet photo to score photo quality, detect non-pet uploads, and match an
              overlooked shelter twin right inside this browser tab.
            </p>
          </div>

          <div
            className={`dropzone${dragOver ? ' dragover' : ''}`}
            role="button"
            tabIndex={0}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const f = e.dataTransfer.files[0];
              if (f) handleFile(f);
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFile(f);
              }}
            />
            <p style={{ fontWeight: 600 }}>Drop a photo here or click to choose a file</p>
            <p className="muted small" style={{ marginTop: 4 }}>
              Runs locally via ONNX Runtime Web (WASM). Photos never leave your device.
            </p>
          </div>

          <div className="row">
            <span className="small muted">One-click judge samples:</span>
            <button
              type="button"
              className="btn btn-outline"
              disabled={analyzing}
              onClick={() => void analyzeImageUrl(sampleUrl('sample_dog.jpg'), 'Kopi')}
            >
              Test Dog
            </button>
            <button
              type="button"
              className="btn btn-outline"
              disabled={analyzing}
              onClick={() => void analyzeImageUrl(sampleUrl('sample_cat.jpg'), 'Teh')}
            >
              Test Cat
            </button>
            <button
              type="button"
              className="btn btn-outline"
              disabled={analyzing}
              onClick={() => void analyzeImageUrl(sampleUrl('sample_nonpet_ood.jpg'), 'Checkerboard')}
            >
              Non-Pet OOD Test
            </button>
          </div>

          <div className="field">
            <label htmlFor="donor-pet-name">Your pet name (used on the Twin Impact Card)</label>
            <input
              id="donor-pet-name"
              type="text"
              value={donorPetName}
              maxLength={24}
              onChange={(e) => setDonorPetName(e.target.value)}
            />
          </div>

          {imgSrc && (
            <img className="preview-img" src={imgSrc} alt="Uploaded pet preview for local ONNX analysis" />
          )}

          {error && <div className="alert alert-crimson">{error}</div>}
          {analyzing && (
            <div className="alert alert-pine">
              Running quantized browser ONNX inference (0 ms server / $0.00 GPU)...
            </div>
          )}
        </section>

        <section className="panel stack" aria-label="Inference results">
          {!result && !analyzing && (
            <div className="panel-tint stack">
              <h3 className="subsection-title">Ready for local inference</h3>
              <p className="muted">
                Choose a photo or click <strong>Test Dog</strong> to load the static opset-17 ONNX
                vision network and search {twinIndex.count} quantized shelter embeddings locally.
              </p>
            </div>
          )}

          {result && (
            <>
              <div className="row-between">
                <span className="subsection-title">Local ONNX readout</span>
                <span className="badge badge-pine">
                  {result.inferenceMs.toFixed(0)} ms in-browser · $0.00 GPU
                </span>
              </div>

              <div className="stat-strip">
                <div className="stat-box">
                  <div className="stat-label">Pawpularity score</div>
                  <div className="stat-value">{result.pawpularity.toFixed(1)}</div>
                </div>
                <div className="stat-box">
                  <div className="stat-label">Pet confidence</div>
                  <div className="stat-value">
                    {(result.petInDistProb * 100).toFixed(0)}%
                  </div>
                </div>
                <div className="stat-box">
                  <div className="stat-label">Closest catalog dHash</div>
                  <div className="stat-value">{result.minCatalogHamming} bits</div>
                </div>
              </div>

              {!result.isPet ? (
                <div className="alert alert-crimson stack" style={{ gap: 6 }}>
                  <strong>Out-of-distribution upload blocked from matching</strong>
                  <span>{result.oodReason}</span>
                  <span className="small">
                    Fix: upload a natural photograph showing a dog or cat face clearly lit.
                  </span>
                </div>
              ) : (
                <>
                  <div className="stack" style={{ gap: 8 }}>
                    <div className="subsection-title">Photo composition diagnostics (12 flags)</div>
                    {result.traits.map((t) => (
                      <div className="bar-row" key={t.name}>
                        <span>{t.name}</span>
                        <div className="bar-track">
                          <div
                            className={`bar-fill${t.probability < 0.35 ? ' amber' : ''}`}
                            style={{ width: `${Math.round(t.probability * 100)}%` }}
                          />
                        </div>
                        <span className="small muted">{Math.round(t.probability * 100)}%</span>
                      </div>
                    ))}
                  </div>

                  {lowestTraits.length > 0 && (
                    <div className="panel-tint stack" style={{ gap: 6 }}>
                      <div className="subsection-title">Highest-leverage photo fixes</div>
                      {lowestTraits.map((tr) => (
                        <p key={tr.name} className="small muted">
                          <strong>{tr.name}:</strong> {tr.tip}
                        </p>
                      ))}
                    </div>
                  )}

                  <div className="stack" style={{ gap: 10 }}>
                    <div className="subsection-title">
                      Top 3 urgency-weighted Shelter Twins (65% visual + 35% wait risk)
                    </div>
                    {result.topTwins.map((item) => {
                      const isSel = selectedTwin?.pet.pet_id === item.pet.pet_id;
                      const displayName = sanitizePetName(item.pet.name);
                      return (
                        <div
                          key={item.pet.pet_id}
                          className={`twin-card${isSel ? ' selected' : ''}`}
                        >
                          <div className="row-between">
                            <div>
                              <strong style={{ fontFamily: 'var(--font-serif)', fontSize: 19 }}>
                                {displayName}
                              </strong>{' '}
                              <span className="muted small">
                                {item.pet.species}, {item.pet.age_months}m · {item.pet.pet_id}
                              </span>
                            </div>
                            <span className="badge badge-crimson">
                              {(item.pet.long_stay_risk * 100).toFixed(0)}% &gt;100d risk
                            </span>
                          </div>
                          <div className="row-between small muted">
                            <span>
                              Cosine {(item.cosine * 100).toFixed(1)}% · Next care:{' '}
                              {item.pet.milestone_label} (RM {item.pet.milestone_rm})
                            </span>
                            <button
                              type="button"
                              className={`btn ${isSel ? 'btn-pine' : 'btn-outline'}`}
                              onClick={() => {
                                setSelectedTwin(item);
                                setCheckoutAmount(item.pet.milestone_rm);
                              }}
                            >
                              {isSel ? 'Selected' : 'Select twin'}
                            </button>
                          </div>
                        </div>
                      );
                    })}

                    {selectedTwin && (
                      <div className="row-between panel-tint">
                        <div>
                          <strong>Sponsor {sanitizePetName(selectedTwin.pet.name)}</strong>
                          <p className="small muted">
                            Simulated micro-sponsorship unlocks a shareable Twin Impact Card.
                          </p>
                        </div>
                        <button
                          type="button"
                          className="btn btn-amber"
                          onClick={() => {
                            setCheckoutAmount(selectedTwin.pet.milestone_rm);
                            setCheckoutOpen(true);
                          }}
                        >
                          Sponsor RM {selectedTwin.pet.milestone_rm}
                        </button>
                      </div>
                    )}
                  </div>
                </>
              )}
            </>
          )}
        </section>
      </div>

      {receiptCode && selectedTwin && (
        <section className="panel stack" aria-label="Twin Impact Card">
          <div className="row-between">
            <div>
              <h3 className="section-title">Twin Impact Card generated</h3>
              <p className="muted small">
                Simulated DuitNow receipt #{receiptCode} (no real money charged).
              </p>
            </div>
            <button
              type="button"
              className="btn btn-pine"
              onClick={() => {
                if (cardCanvasRef.current) {
                  downloadCanvasPng(
                    cardCanvasRef.current,
                    `furfund-twin-${selectedTwin.pet.pet_id}.png`
                  );
                }
              }}
            >
              Download PNG
            </button>
          </div>
          <canvas ref={cardCanvasRef} className="twin-canvas" />
        </section>
      )}

      {checkoutOpen && selectedTwin && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Simulated checkout">
          <div className="modal-card">
            <div className="row-between">
              <h3 className="section-title">Sponsor {sanitizePetName(selectedTwin.pet.name)}</h3>
              <button
                type="button"
                className="btn btn-outline"
                onClick={() => setCheckoutOpen(false)}
              >
                Close
              </button>
            </div>
            <div className="alert alert-amber small">
              Simulated checkout only. No card data or live payment is processed.
            </div>
            <div className="row">
              {PRESET_AMOUNTS.map((m) => (
                <button
                  key={m.rm}
                  type="button"
                  className={`btn ${checkoutAmount === m.rm ? 'btn-amber' : 'btn-outline'}`}
                  onClick={() => setCheckoutAmount(m.rm)}
                >
                  RM {m.rm}
                </button>
              ))}
            </div>
            <div className="row">
              <button
                type="button"
                className={`btn ${checkoutRail === 'duitnow' ? 'btn-pine' : 'btn-outline'}`}
                onClick={() => setCheckoutRail('duitnow')}
              >
                DuitNow QR (0.0% NGO fee)
              </button>
              <button
                type="button"
                className={`btn ${checkoutRail === 'stripe' ? 'btn-pine' : 'btn-outline'}`}
                onClick={() => setCheckoutRail('stripe')}
              >
                Stripe MY (3% + RM 1)
              </button>
            </div>
            <p className="small muted">
              Net to shelter:{' '}
              <strong>
                RM{' '}
                {(checkoutRail === 'duitnow'
                  ? checkoutAmount
                  : Math.max(0, checkoutAmount * 0.97 - 1)
                ).toFixed(2)}
              </strong>{' '}
              out of RM {checkoutAmount.toFixed(2)}
            </p>
            <button type="button" className="btn btn-amber" onClick={confirmSimulatedCheckout}>
              Complete simulated sponsorship
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
