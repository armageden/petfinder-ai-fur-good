import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import fixture from './python_parity_fixture.json';
import {
  extractAdoptionFeatures,
  predictAdoptionFromJson,
  predictFraudFromJson,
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
  it('extracts identical 23 adoption features as Python', () => {
    expect(adoptionModel.feature_names).toEqual(fixture.adoption_feature_names);
    for (const tc of fixture.adoption_cases) {
      const tsFeats = extractAdoptionFeatures(tc.input as AdoptionInput);
      expect(tsFeats).toHaveLength(tc.features.length);
      for (let i = 0; i < tsFeats.length; i += 1) {
        expect(Math.abs(tsFeats[i] - tc.features[i])).toBeLessThan(1e-6);
      }
    }
  });

  it('matches Python adoption LightGBM + isotonic predictions within 1e-5', () => {
    for (const tc of fixture.adoption_cases) {
      const tsFeats = extractAdoptionFeatures(tc.input as AdoptionInput);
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
});
