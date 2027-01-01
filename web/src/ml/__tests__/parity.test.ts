import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import fixture from './python_parity_fixture.json';
import {
  extractAdoptionFeaturesForModel,
  parseEmbedPetParams,
  predictAdoptionFromJson,
  predictFraudFromJson,
  scoreTfidfText,
} from '../lgbm';
import { hammingDistanceHex, sanitizePetName } from '../vision';
import type { AdoptionInput, AdoptionModelArtifact, FraudModelArtifact } from '../types';

const webRoot = resolve(__dirname, '../../..');
const adoptionModel = JSON.parse(
  readFileSync(resolve(webRoot, 'public/artifacts/adoption_risk_model.json'), 'utf-8')
) as AdoptionModelArtifact;
const fraudModel = JSON.parse(
  readFileSync(resolve(webRoot, 'public/artifacts/fraud_bot_guard.json'), 'utf-8')
) as FraudModelArtifact;

describe('Python ↔ TypeScript ML Parity', () => {
  it('extracts identical adoption features as Python', () => {
    expect(adoptionModel.feature_names).toEqual(fixture.adoption_feature_names);
    for (const tc of fixture.adoption_cases) {
      const tsFeats = extractAdoptionFeaturesForModel(tc.input as AdoptionInput, adoptionModel);
      expect(tsFeats).toHaveLength(tc.features.length);
      for (let i = 0; i < tsFeats.length; i += 1) {
        expect(Math.abs(tsFeats[i] - tc.features[i])).toBeLessThan(1e-6);
      }
    }
  });

  it('matches Python adoption LightGBM + isotonic predictions within 1e-5', () => {
    for (const tc of fixture.adoption_cases) {
      const tsFeats = extractAdoptionFeaturesForModel(tc.input as AdoptionInput, adoptionModel);
      const { rawProb, calibratedProb } = predictAdoptionFromJson(adoptionModel, tsFeats);
      expect(Math.abs(rawProb - tc.raw_prob)).toBeLessThan(1e-5);
      expect(Math.abs(calibratedProb - tc.calibrated_prob)).toBeLessThan(1e-5);
    }
  });

  it('matches Python fraud LightGBM predictions within 1e-5', () => {
    expect(fraudModel.feature_names).toEqual(fixture.fraud_feature_names);
    for (const tc of fixture.fraud_cases) {
      const tsProb = predictFraudFromJson(fraudModel, tc.features);
      expect(Math.abs(tsProb - tc.fraud_prob)).toBeLessThan(1e-5);
    }
  });

  it('computes exact 64-bit dHash Hamming distances', () => {
    expect(hammingDistanceHex('0000000000000000', '0000000000000000')).toBe(0);
    expect(hammingDistanceHex('000000000000000f', '0000000000000000')).toBe(4);
    expect(hammingDistanceHex('ffffffffffffffff', '0000000000000000')).toBe(64);
    expect(hammingDistanceHex('0123456789abcdef', '0123456789abcdff')).toBe(1);
  });

  it('sanitizes mojibake bytes in legacy PetFinder CSV pet names', () => {
    expect(sanitizePetName('ðŸ’°ðŸ ¾88ðŸ ¾ðŸ’°FattFatt')).toBe('88 FattFatt');
    expect(sanitizePetName('Momma')).toBe('Momma');
    expect(sanitizePetName('ðŸ ¾ðŸ ¾')).toBe('Shelter Rescue');
  });

  it('computes exact sublinear L2-normalized TF-IDF scores and v2 38-feature vectors', () => {
    const mockTfidf = {
      vocab: { urgent: 0, vet: 1, 'urgent vet': 2 },
      idf: [1.5, 1.8, 2.0],
      weights: [0.6, 0.4, 0.8],
      bias: -0.25,
      sublinear_tf: true,
    };
    const score = scoreTfidfText('Urgent vet urgent!', mockTfidf);
    const v0 = (1 + Math.log(2)) * 1.5;
    const v1 = 1.0 * 1.8;
    const v2 = 1.0 * 2.0;
    const norm = Math.sqrt(v0 * v0 + v1 * v1 + v2 * v2);
    const expected = -0.25 + (v0 * 0.6 + v1 * 0.4 + v2 * 0.8) / norm;
    expect(Math.abs(score - expected)).toBeLessThan(1e-6);

    const v2Feats = extractAdoptionFeaturesForModel(
      fixture.adoption_cases[0].input as AdoptionInput,
      { feature_names: new Array(38).fill('f'), tfidf_model: mockTfidf }
    );
    expect(v2Feats).toHaveLength(38);
  });

  it('parses and safely clamps parameterized ?embed=widget query parameters', () => {
    const fallback = fixture.adoption_cases[0].input as AdoptionInput;
    const parsed = parseEmbedPetParams(
      '?embed=widget&type=cat&age=4&sterilized=1&vaccinated=1&dewormed=1&fee=0&photos=5&name=Mochi',
      fallback
    );
    expect(parsed.petName).toBe('Mochi');
    expect(parsed.pet.Type).toBe(2);
    expect(parsed.pet.Age).toBe(4);
    expect(parsed.pet.Sterilized).toBe(1);
    expect(parsed.pet.Vaccinated).toBe(1);
    expect(parsed.pet.Dewormed).toBe(1);
    expect(parsed.pet.Fee).toBe(0);
    expect(parsed.pet.PhotoAmt).toBe(5);

    const clamped = parseEmbedPetParams('?age=999&type=unknown&sterilized=notanumber&fee=-50&photos=99', fallback);
    expect(clamped.petName).toBeNull();
    expect(clamped.pet.Type).toBe(fallback.Type);
    expect(clamped.pet.Age).toBe(240);
    expect(clamped.pet.Sterilized).toBe(fallback.Sterilized);
    expect(clamped.pet.Fee).toBe(0);
    expect(clamped.pet.PhotoAmt).toBe(30);

    const untouched = parseEmbedPetParams('', fallback);
    expect(untouched.petName).toBeNull();
    expect(untouched.pet.Age).toBe(fallback.Age);
    expect(untouched.pet.Description).toBe(fallback.Description);
  });
});
