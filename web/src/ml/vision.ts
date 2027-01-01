import * as ort from 'onnxruntime-web';
import type { ShelterTwinIndex, ShelterTwinRecord } from './types';

export const PAWPULARITY_TRAITS = [
  'Subject Focus',
  'Eyes',
  'Face',
  'Near',
  'Action',
  'Accessory',
  'Group',
  'Collage',
  'Human',
  'Occlusion',
  'Info',
  'Blur',
] as const;

const TRAIT_TIPS: Record<(typeof PAWPULARITY_TRAITS)[number], string> = {
  'Subject Focus': 'Keep your pet as the crisp center subject against a quiet background.',
  Eyes: 'Angle toward natural window light so both eyes catch clear highlights.',
  Face: 'Capture a front-facing or three-quarter expression instead of a top-down view.',
  Near: 'Step closer so the pet fills at least half of the frame.',
  Action: 'Show a subtle playful moment or attentive head tilt.',
  Accessory: 'A clean collar or bandana can lift profile recall without hiding fur.',
  Group: 'Single-pet portraits convert faster than crowded group shots.',
  Collage: 'Avoid multi-photo collages; upload separate clean frames instead.',
  Human: 'Keep hands and clutter minimal unless reassuring a shy rescue.',
  Occlusion: 'Move cage bars, bowls, or leashes out of the pet silhouette.',
  Info: 'Remove overlaid price text or heavy stickers from the photo.',
  Blur: 'Hold steady or tap to focus on the snout to eliminate motion blur.',
};

const IMAGE_SIZE = 224;
let cachedSession: ort.InferenceSession | null = null;
let cachedUrl: string | null = null;

export function sanitizePetName(raw: string): string {
  // Strip UTF-8-as-Latin-1/CP-1252 mojibake and emoji bytes from legacy CSV names
  // so HTML and Canvas serif fonts render legible text with zero broken glyphs.
  const cleaned = (raw ?? '')
    .replace(/[^A-Za-z0-9 '&.,#-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned || 'Shelter Rescue';
}

function sigmoid(x: number): number {
  return 1.0 / (1.0 + Math.exp(-Math.max(-50, Math.min(50, x))));
}

export async function warmVisionSession(onnxUrl: string): Promise<void> {
  try {
    await loadVisionSession(onnxUrl);
  } catch {
    // Silent background pre-warm; real user action surfaces any load error.
  }
}

export async function loadVisionSession(onnxUrl: string): Promise<ort.InferenceSession> {
  if (cachedSession && cachedUrl === onnxUrl) {
    return cachedSession;
  }
  const baseUrl = import.meta.env.BASE_URL || './';
  const ortRel = `${baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`}ort/`;
  ort.env.wasm.wasmPaths =
    typeof window !== 'undefined' ? new URL(ortRel, window.location.href).href : ortRel;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const session = await ort.InferenceSession.create(onnxUrl, {
    executionProviders: ['wasm'],
  });
  cachedSession = session;
  cachedUrl = onnxUrl;
  return session;
}

export function preprocessCanvasImage(
  img: HTMLImageElement | HTMLCanvasElement,
  normalization: 'imagenet' | 'minus_one_one' = 'minus_one_one'
): Float32Array {
  const canvas = document.createElement('canvas');
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not initialize 2D canvas context for ONNX preprocessing.');
  }
  ctx.drawImage(img, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const { data } = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const area = IMAGE_SIZE * IMAGE_SIZE;
  const tensor = new Float32Array(3 * area);
  if (normalization === 'imagenet') {
    for (let i = 0; i < area; i += 1) {
      const off = i * 4;
      tensor[i] = (data[off] / 255.0 - 0.485) / 0.229;
      tensor[area + i] = (data[off + 1] / 255.0 - 0.456) / 0.224;
      tensor[2 * area + i] = (data[off + 2] / 255.0 - 0.406) / 0.225;
    }
  } else {
    for (let i = 0; i < area; i += 1) {
      const off = i * 4;
      tensor[i] = (data[off] / 255.0 - 0.5) * 2.0;
      tensor[area + i] = (data[off + 1] / 255.0 - 0.5) * 2.0;
      tensor[2 * area + i] = (data[off + 2] / 255.0 - 0.5) * 2.0;
    }
  }
  return tensor;
}

export function computeDhash64Hex(img: HTMLImageElement | HTMLCanvasElement): string {
  // Progressive high-quality downscale reduces aliasing drift vs Pillow LANCZOS.
  const mid = document.createElement('canvas');
  mid.width = 36;
  mid.height = 32;
  const mctx = mid.getContext('2d');
  if (mctx) {
    mctx.imageSmoothingEnabled = true;
    mctx.imageSmoothingQuality = 'high';
    mctx.drawImage(img, 0, 0, 36, 32);
  }

  const canvas = document.createElement('canvas');
  canvas.width = 9;
  canvas.height = 8;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return '0'.repeat(16);
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(mctx ? mid : img, 0, 0, 9, 8);
  const { data } = ctx.getImageData(0, 0, 9, 8);
  const gray = new Float32Array(72);
  for (let i = 0; i < 72; i += 1) {
    const off = i * 4;
    // Standard ITU-R BT.601 luminance matching Pillow convert("L")
    gray[i] = 0.299 * data[off] + 0.587 * data[off + 1] + 0.114 * data[off + 2];
  }
  let bits = 0n;
  for (let row = 0; row < 8; row += 1) {
    for (let col = 0; col < 8; col += 1) {
      const left = gray[row * 9 + col];
      const right = gray[row * 9 + col + 1];
      bits = (bits << 1n) | (right > left ? 1n : 0n);
    }
  }
  return bits.toString(16).padStart(16, '0');
}

export function hammingDistanceHex(hexA: string, hexB: string): number {
  let x = BigInt(`0x${hexA || '0'}`) ^ BigInt(`0x${hexB || '0'}`);
  let dist = 0;
  while (x > 0n) {
    dist += Number(x & 1n);
    x >>= 1n;
  }
  return dist;
}

function cosineSimilarityInt8(query: Float32Array, pet: ShelterTwinRecord): number {
  const scale = pet.emb_scale;
  const vec = pet.emb_int8;
  let dot = 0;
  let normQ = 0;
  let normP = 0;
  const len = Math.min(query.length, vec.length);
  for (let i = 0; i < len; i += 1) {
    const p = vec[i] * scale;
    const q = query[i];
    dot += q * p;
    normQ += q * q;
    normP += p * p;
  }
  const denom = Math.sqrt(normQ) * Math.sqrt(normP);
  return denom > 1e-8 ? dot / denom : 0;
}

function detectSyntheticOodFallback(img: HTMLImageElement | HTMLCanvasElement): boolean {
  // Lightweight bimodal/solid-fill guard complementing the distilled ONNX OOD head
  // (catches flat solid uploads and stark grayscale checkerboards even after JPEG ringing).
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) return false;
  ctx.drawImage(img, 0, 0, 64, 64);
  const { data } = ctx.getImageData(0, 0, 64, 64);
  const bins = new Uint32Array(16);
  const totalPixels = 64 * 64;
  let extremeGrayCount = 0;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const lum = (r + g + b) / 3;
    const sat = Math.max(r, g, b) - Math.min(r, g, b);
    if ((lum < 55 || lum > 200) && sat < 16) {
      extremeGrayCount += 1;
    }
    bins[Math.min(15, lum >> 4)] += 1;
  }
  let maxBin = 0;
  for (let b = 0; b < 16; b += 1) {
    if (bins[b] > maxBin) maxBin = bins[b];
  }
  return extremeGrayCount / totalPixels >= 0.8 || maxBin / totalPixels >= 0.9;
}

export interface TraitScore {
  name: string;
  probability: number;
  tip: string;
}

export interface RankedShelterTwin {
  pet: ShelterTwinRecord;
  cosine: number;
  dhashDistance: number;
  combinedScore: number;
}

export interface VisionAnalysisResult {
  pawpularity: number;
  traits: TraitScore[];
  embedding: Float32Array;
  petInDistProb: number;
  petOodProb: number;
  isPet: boolean;
  oodReason: string | null;
  dhash64: string;
  topTwins: RankedShelterTwin[];
  maxCatalogCosine: number;
  minCatalogHamming: number;
  loadMs: number;
  inferenceMs: number;
}

export async function runVisionInference(
  img: HTMLImageElement | HTMLCanvasElement,
  twinIndex: ShelterTwinIndex,
  onnxUrl: string,
  normalization: 'imagenet' | 'minus_one_one' = 'minus_one_one'
): Promise<VisionAnalysisResult> {
  const alreadyLoaded = cachedSession !== null && cachedUrl === onnxUrl;
  const tLoad = performance.now();
  const session = await loadVisionSession(onnxUrl);
  const loadMs = alreadyLoaded ? 0 : performance.now() - tLoad;

  const t0 = performance.now();
  const inputData = preprocessCanvasImage(img, normalization);
  const inputTensor = new ort.Tensor('float32', inputData, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
  const outputs = await session.run({ image: inputTensor });

  const pawArr = outputs.pawpularity.data as Float32Array;
  const traitLogits = outputs.traits_logits.data as Float32Array;
  const embArr = outputs.embedding.data as Float32Array;
  const oodLogits = outputs.pet_ood_logit.data as Float32Array;

  const pawpularity = Math.max(1, Math.min(100, Number(pawArr[0])));
  const petInDistProb = sigmoid(Number(oodLogits[0]));
  const flatPatternOod = detectSyntheticOodFallback(img);
  const petOodProb = flatPatternOod ? Math.max(1 - petInDistProb, 0.91) : 1 - petInDistProb;
  const isPet = !flatPatternOod && petInDistProb >= 0.35;
  const oodReason = flatPatternOod
    ? 'Stark bi-tone or flat non-photo pattern detected (high-contrast geometry guard).'
    : !isPet
      ? `Vision OOD head flagged low pet confidence (${(petInDistProb * 100).toFixed(1)}%).`
      : null;

  const traits: TraitScore[] = PAWPULARITY_TRAITS.map((name, idx) => ({
    name,
    probability: sigmoid(Number(traitLogits[idx] ?? 0)),
    tip: TRAIT_TIPS[name],
  }));

  const dhash64 = computeDhash64Hex(img);
  let maxCatalogCosine = -1;
  let minCatalogHamming = 64;

  const ranked: RankedShelterTwin[] = twinIndex.pets.map((pet) => {
    const cosine = cosineSimilarityInt8(embArr, pet);
    const dhashDistance = hammingDistanceHex(dhash64, pet.dhash64);
    if (cosine > maxCatalogCosine) maxCatalogCosine = cosine;
    if (dhashDistance < minCatalogHamming) minCatalogHamming = dhashDistance;
    const normalizedCos = (cosine + 1) * 0.5;
    const combinedScore = 0.65 * normalizedCos + 0.35 * pet.long_stay_risk;
    return { pet, cosine, dhashDistance, combinedScore };
  });

  ranked.sort((a, b) => b.combinedScore - a.combinedScore);
  const inferenceMs = performance.now() - t0;

  return {
    pawpularity,
    traits,
    embedding: new Float32Array(embArr),
    petInDistProb,
    petOodProb,
    isPet,
    oodReason,
    dhash64,
    topTwins: ranked.slice(0, 3),
    maxCatalogCosine: Math.max(0, maxCatalogCosine),
    minCatalogHamming,
    loadMs,
    inferenceMs,
  };
}

export interface HashcashResult {
  nonce: number;
  hashHex: string;
  solveMs: number;
  leadingZeroBits: number;
}

export async function solveHashcashPoW(
  payload: string,
  leadingZeroBits = 12
): Promise<HashcashResult> {
  const t0 = performance.now();
  const encoder = new TextEncoder();
  const fullZeroBytes = Math.floor(leadingZeroBits / 8);
  const remBits = leadingZeroBits % 8;
  const mask = remBits === 0 ? 0 : (0xff << (8 - remBits)) & 0xff;

  let nonce = 0;
  while (nonce < 500000) {
    const digest = await crypto.subtle.digest('SHA-256', encoder.encode(`${payload}:${nonce}`));
    const bytes = new Uint8Array(digest);
    let ok = true;
    for (let i = 0; i < fullZeroBytes; i += 1) {
      if (bytes[i] !== 0) {
        ok = false;
        break;
      }
    }
    if (ok && remBits > 0 && (bytes[fullZeroBytes] & mask) !== 0) {
      ok = false;
    }
    if (ok) {
      const hashHex = Array.from(bytes)
        .map((b) => b.toString(16).padStart(2, '0'))
        .join('');
      return {
        nonce,
        hashHex,
        solveMs: performance.now() - t0,
        leadingZeroBits,
      };
    }
    nonce += 1;
  }
  return {
    nonce,
    hashHex: '00000000',
    solveMs: performance.now() - t0,
    leadingZeroBits,
  };
}
