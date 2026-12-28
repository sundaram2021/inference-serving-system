import { afterEach, expect, it, vi } from 'vitest';
import { loadConfig } from '../src/config.js';

afterEach(() => vi.unstubAllEnvs());

it('requires explicit CUDA selection and rejects unknown devices', () => {
  vi.stubEnv('ONNX_DEVICE', undefined);
  expect(loadConfig().real.device).toBe('cpu');
  vi.stubEnv('ONNX_DEVICE', 'cuda');
  expect(loadConfig().real.device).toBe('cuda');
  vi.stubEnv('ONNX_DEVICE', 'gpu');
  expect(() => loadConfig()).toThrow('Invalid env ONNX_DEVICE');
});

it('refuses to start a CUDA worker if the provider is missing', async () => {
  vi.stubEnv('ONNX_DEVICE', 'cuda');
  vi.doMock('node:fs/promises', async (original) => ({
    ...(await original<typeof import('node:fs/promises')>()),
    access: async () => {
      throw new Error('missing');
    },
  }));
  vi.resetModules();
  try {
    const { buildBackend } = await import('../src/server.js');
    await expect(buildBackend({ mode: 'real', logLevel: 'silent' })).rejects.toThrow('CUDA provider');
  } finally {
    vi.doUnmock('node:fs/promises');
    vi.resetModules();
  }
});
