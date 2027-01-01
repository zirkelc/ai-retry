import { Errors } from 'ai-test-kit';
import {
  context,
  SpanStatusCode,
  trace,
  type Tracer,
} from '@opentelemetry/api';
import { AsyncLocalStorageContextManager } from '@opentelemetry/context-async-hooks';
import type { InMemorySpanExporter } from '@opentelemetry/sdk-trace-base';
import { APICallError } from 'ai';
import { beforeEach, describe, expect, it } from 'vitest';
import {
  MockEmbeddingModel,
  MockImageModel,
  MockLanguageModel,
  Streams,
  attemptSpans,
  createRetryableModel,
  createSpanExporter,
  errorStreamChunks,
  findSpan,
  mockEmbeddings,
  mockImageResult,
  retryableError,
  successStreamChunks,
} from './test-utils.js';
import { isErrorAttempt } from './guards.js';
import type {
  EmbeddingModel,
  ImageModel,
  LanguageModel,
  ModelRetryable,
} from '../types.js';

let exporter: InMemorySpanExporter;
let tracer: Tracer;

beforeEach(() => {
  ({ exporter, tracer } = createSpanExporter());
});

describe('telemetry', () => {
  describe('generateText', () => {
    it('should not emit spans when telemetry is not configured', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from('ok');
      const model = createRetryableModel({ model: baseModel, retries: [] });

      // Act
      await model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      expect(exporter.getFinishedSpans().length).toBe(0);
    });

    it('should not emit spans when telemetry is disabled', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from('ok');
      const model = createRetryableModel({
        model: baseModel,
        retries: [],
        telemetry: { isEnabled: false, tracer },
      });

      // Act
      await model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      expect(exporter.getFinishedSpans().length).toBe(0);
    });

    it('should emit an operation span and one attempt span on success', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from('ok');
      const model = createRetryableModel({
        model: baseModel,
        retries: [],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      await model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      const operation = findSpan(exporter, 'ai_retry.doGenerate');
      const attempts = attemptSpans(exporter);
      expect(attempts.length).toBe(1);

      expect(operation.attributes['ai_retry.operation']).toBe('doGenerate');
      expect(operation.attributes['gen_ai.operation.name']).toBe('chat');
      expect(operation.attributes['ai_retry.outcome']).toBe('success');
      expect(operation.attributes['ai_retry.attempts']).toBe(1);
      expect(operation.attributes['ai_retry.model.start']).toBe(
        `mock-provider/${baseModel.modelId}`,
      );
      expect(operation.attributes['ai_retry.model.final']).toBe(
        `mock-provider/${baseModel.modelId}`,
      );

      expect(attempts[0]!.attributes['ai_retry.attempt.number']).toBe(1);
      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe(
        'success',
      );
      expect(attempts[0]!.attributes['ai_retry.attempt.type']).toBe('result');
      expect(attempts[0]!.attributes['ai_retry.attempt.model']).toBe(
        `mock-provider/${baseModel.modelId}`,
      );
      expect(attempts[0]!.attributes['ai_retry.attempt.finish_reason']).toBe(
        'stop',
      );

      /**
       * Standard gen_ai attributes are kept alongside the ai_retry.* ones so
       * backends like Langfuse export and render attempt spans by default.
       */
      expect(attempts[0]!.attributes['gen_ai.request.model']).toBe(
        baseModel.modelId,
      );

      /** The attempt span nests under the operation span. */
      expect(attempts[0]!.parentSpanContext?.spanId).toBe(
        operation.spanContext().spanId,
      );
    });

    it.each([
      ['azure.responses', 'azure.ai.inference'],
      ['azure-openai.chat', 'azure.ai.openai'],
      ['openai.responses', 'openai'],
      ['google.vertex.chat', 'gcp.vertex_ai'],
      ['google-vertex', 'gcp.vertex_ai'],
      ['google.generative-ai', 'gcp.gemini'],
      ['google.chat', 'gcp.gemini'],
      ['amazon-bedrock', 'aws.bedrock'],
      ['bedrock.chat', 'aws.bedrock'],
      ['xai.responses', 'x_ai'],
      ['mistral.chat', 'mistral_ai'],
      ['Anthropic-Messages', 'anthropic'],
      ['cohere.chat', 'cohere'],
      ['groq.chat', 'groq'],
      ['deepseek.chat', 'deepseek'],
      ['perplexity.chat', 'perplexity'],
      ['gateway', 'gateway'],
      ['OpenAICompatible.chat', 'OpenAICompatible.chat'],
    ])(
      'should report %s as %s without changing the attempt model',
      async (provider, expected) => {
        const baseModel = MockLanguageModel.from('ok', { provider });
        const model = createRetryableModel({
          model: baseModel,
          retries: [],
          telemetry: { isEnabled: true, tracer },
        });

        await model.doGenerate(MockLanguageModel.callOptions());

        const { attributes } = attemptSpans(exporter)[0]!;
        expect(attributes['gen_ai.provider.name']).toBe(expected);
        expect(attributes['ai_retry.attempt.model']).toBe(
          `${provider}/${baseModel.modelId}`,
        );
      },
    );

    it('should record the failed attempt and the successful fallback', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from({ doGenerate: retryableError });
      const fallbackModel = MockLanguageModel.from('ok');
      const fallback: ModelRetryable<LanguageModel> = (ctx) =>
        isErrorAttempt(ctx.current)
          ? { model: fallbackModel, maxAttempts: 1 }
          : undefined;
      const model = createRetryableModel({
        model: baseModel,
        retries: [fallback],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      await model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      const attempts = attemptSpans(exporter);
      expect(attempts.length).toBe(2);

      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe('retry');
      expect(attempts[0]!.attributes['ai_retry.attempt.type']).toBe('error');
      expect(attempts[0]!.attributes['ai_retry.attempt.model']).toBe(
        `mock-provider/${baseModel.modelId}`,
      );
      expect(attempts[0]!.attributes['ai_retry.attempt.error.name']).toBe(
        retryableError.name,
      );
      expect(attempts[0]!.attributes['ai_retry.attempt.error.message']).toBe(
        retryableError.message,
      );
      expect(attempts[0]!.attributes['ai_retry.attempt.error.status']).toBe(
        429,
      );
      expect(attempts[0]!.status.code).toBe(SpanStatusCode.ERROR);

      expect(attempts[1]!.attributes['ai_retry.attempt.outcome']).toBe(
        'success',
      );
      expect(attempts[1]!.attributes['ai_retry.attempt.type']).toBe('result');
      expect(attempts[1]!.attributes['ai_retry.attempt.model']).toBe(
        `mock-provider/${fallbackModel.modelId}`,
      );
      expect(attempts[1]!.status.code).toBe(SpanStatusCode.UNSET);

      const operation = findSpan(exporter, 'ai_retry.doGenerate');
      expect(operation.attributes['ai_retry.outcome']).toBe('success');
      expect(operation.attributes['ai_retry.attempts']).toBe(2);
      expect(operation.attributes['ai_retry.model.final']).toBe(
        `mock-provider/${fallbackModel.modelId}`,
      );
      expect(operation.status.code).toBe(SpanStatusCode.UNSET);
    });

    it('should record the error name, message, and cause on the attempt', async () => {
      // Arrange
      const cause = new Error('underlying socket failure');
      cause.name = 'SocketError';
      const wrappedError = Errors.from({
        message: 'upstream request failed',
        url: '',
        requestBodyValues: {},
        statusCode: 500,
        isRetryable: true,
        cause,
      });
      const baseModel = MockLanguageModel.from({ doGenerate: wrappedError });
      const fallbackModel = MockLanguageModel.from('ok');
      const fallback: ModelRetryable<LanguageModel> = (ctx) =>
        isErrorAttempt(ctx.current)
          ? { model: fallbackModel, maxAttempts: 1 }
          : undefined;
      const model = createRetryableModel({
        model: baseModel,
        retries: [fallback],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      await model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      const attempt = attemptSpans(exporter)[0]!;
      expect(attempt.attributes['ai_retry.attempt.error.name']).toBe(
        wrappedError.name,
      );
      expect(attempt.attributes['ai_retry.attempt.error.message']).toBe(
        'upstream request failed',
      );
      expect(attempt.attributes['ai_retry.attempt.error.cause.name']).toBe(
        'SocketError',
      );
      expect(attempt.attributes['ai_retry.attempt.error.cause.message']).toBe(
        'underlying socket failure',
      );
    });

    it('should mark the operation and final attempt as failed when all attempts fail', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from({ doGenerate: retryableError });
      const fallbackModel = MockLanguageModel.from({
        doGenerate: retryableError,
      });
      const fallback: ModelRetryable<LanguageModel> = (ctx) =>
        isErrorAttempt(ctx.current) &&
        APICallError.isInstance(ctx.current.error)
          ? { model: fallbackModel, maxAttempts: 1 }
          : undefined;
      const model = createRetryableModel({
        model: baseModel,
        retries: [fallback],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      const result = model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      await expect(result).rejects.toThrow();

      const attempts = attemptSpans(exporter);
      expect(attempts.length).toBe(2);
      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe('retry');
      expect(attempts[1]!.attributes['ai_retry.attempt.outcome']).toBe(
        'failure',
      );
      expect(attempts[1]!.status.code).toBe(SpanStatusCode.ERROR);

      const operation = findSpan(exporter, 'ai_retry.doGenerate');
      expect(operation.attributes['ai_retry.outcome']).toBe('failure');
      expect(operation.attributes['ai_retry.attempts']).toBe(2);
      expect(operation.status.code).toBe(SpanStatusCode.ERROR);
    });

    it('should record the retry timeout on the attempt that runs under it', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from({ doGenerate: retryableError });
      const fallbackModel = MockLanguageModel.from('ok');
      const fallback: ModelRetryable<LanguageModel> = (ctx) =>
        isErrorAttempt(ctx.current)
          ? { model: fallbackModel, maxAttempts: 1, timeout: 5000 }
          : undefined;
      const model = createRetryableModel({
        model: baseModel,
        retries: [fallback],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      await model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      const attempts = attemptSpans(exporter);
      /** The first attempt ran without a retry-imposed timeout. */
      expect(
        attempts[0]!.attributes['ai_retry.attempt.timeout_ms'],
      ).toBeUndefined();
      /** The fallback attempt ran under the 5s timeout from the retry config. */
      expect(attempts[1]!.attributes['ai_retry.attempt.timeout_ms']).toBe(5000);
    });

    it('should record metadata on the operation span', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from('ok');
      const model = createRetryableModel({
        model: baseModel,
        retries: [],
        telemetry: {
          isEnabled: true,
          tracer,
          metadata: { env: 'test' },
        },
      });

      // Act
      await model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      const operation = findSpan(exporter, 'ai_retry.doGenerate');
      expect(operation.attributes['ai_retry.metadata.env']).toBe('test');
    });

    it('should honor the deprecated experimental_telemetry alias', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from('ok');
      const model = createRetryableModel({
        model: baseModel,
        retries: [],
        experimental_telemetry: { isEnabled: true, tracer },
      });

      // Act
      await model.doGenerate(MockLanguageModel.callOptions());

      // Assert
      const operation = findSpan(exporter, 'ai_retry.doGenerate');
      expect(operation.attributes['ai_retry.outcome']).toBe('success');
      expect(attemptSpans(exporter).length).toBe(1);
    });

    it('should nest the operation span under a surrounding active span', async () => {
      // Arrange
      const contextManager = new AsyncLocalStorageContextManager();
      contextManager.enable();
      context.setGlobalContextManager(contextManager);

      try {
        const baseModel = MockLanguageModel.from('ok');
        const model = createRetryableModel({
          model: baseModel,
          retries: [],
          telemetry: { isEnabled: true, tracer },
        });
        const outer = tracer.startSpan('outer');

        // Act
        await context.with(trace.setSpan(context.active(), outer), async () => {
          await model.doGenerate(MockLanguageModel.callOptions());
        });
        outer.end();

        // Assert
        const operation = findSpan(exporter, 'ai_retry.doGenerate');
        const outerSpan = findSpan(exporter, 'outer');
        expect(operation.parentSpanContext?.spanId).toBe(
          outerSpan.spanContext().spanId,
        );
      } finally {
        context.disable();
      }
    });
  });

  describe('streamText', () => {
    it('should emit a doStream operation and attempt span on a successful stream', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from({
        doStream: successStreamChunks('hi'),
      });
      const model = createRetryableModel({
        model: baseModel,
        retries: [],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      const { stream } = await model.doStream(MockLanguageModel.callOptions());
      await Streams.toArray(stream);

      // Assert
      const operation = findSpan(exporter, 'ai_retry.doStream');
      const attempts = attemptSpans(exporter);
      expect(operation.attributes['ai_retry.operation']).toBe('doStream');
      expect(operation.attributes['gen_ai.operation.name']).toBe('chat');
      expect(operation.attributes['ai_retry.outcome']).toBe('success');
      expect(operation.attributes['ai_retry.attempts']).toBe(1);
      expect(attempts.length).toBe(1);
      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe(
        'success',
      );
      expect(attempts[0]!.attributes['ai_retry.attempt.type']).toBe('result');
      expect(attempts[0]!.attributes['ai_retry.attempt.finish_reason']).toBe(
        'stop',
      );
    });

    it('should record a mid-stream error retry across two attempt spans', async () => {
      // Arrange
      const baseModel = MockLanguageModel.from({
        doStream: errorStreamChunks(retryableError),
      });
      const fallbackModel = MockLanguageModel.from({
        doStream: successStreamChunks('hi'),
      });
      const fallback: ModelRetryable<LanguageModel> = (ctx) =>
        isErrorAttempt(ctx.current)
          ? { model: fallbackModel, maxAttempts: 1 }
          : undefined;
      const model = createRetryableModel({
        model: baseModel,
        retries: [fallback],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      const { stream } = await model.doStream(MockLanguageModel.callOptions());
      await Streams.toArray(stream);

      // Assert
      const attempts = attemptSpans(exporter);
      expect(attempts.length).toBe(2);
      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe('retry');
      expect(attempts[0]!.attributes['ai_retry.attempt.type']).toBe('error');
      expect(attempts[0]!.attributes['ai_retry.attempt.error.name']).toBe(
        retryableError.name,
      );
      expect(attempts[1]!.attributes['ai_retry.attempt.outcome']).toBe(
        'success',
      );
      expect(attempts[1]!.attributes['ai_retry.attempt.type']).toBe('result');

      const operation = findSpan(exporter, 'ai_retry.doStream');
      expect(operation.attributes['ai_retry.outcome']).toBe('success');
      expect(operation.attributes['ai_retry.attempts']).toBe(2);
      expect(operation.attributes['ai_retry.model.final']).toBe(
        `mock-provider/${fallbackModel.modelId}`,
      );
    });

    it('should record a failed attempt and operation when the model sends an error part after content', async () => {
      // Arrange
      const error = new Error('overloaded');
      const baseModel = MockLanguageModel.from({
        doStream: [
          { type: 'stream-start', warnings: [] },
          { type: 'text-start', id: '0' },
          { type: 'text-delta', id: '0', delta: 'Hello' },
          { type: 'error', error },
        ],
      });
      const model = createRetryableModel({
        model: baseModel,
        retries: [],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      const { stream } = await model.doStream(MockLanguageModel.callOptions());
      await Streams.toArray(stream);

      // Assert
      const attempts = attemptSpans(exporter);
      expect(attempts.length).toBe(1);
      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe(
        'failure',
      );
      expect(attempts[0]!.attributes['ai_retry.attempt.error.message']).toBe(
        'overloaded',
      );
      const operation = findSpan(exporter, 'ai_retry.doStream');
      expect(operation.attributes['ai_retry.outcome']).toBe('failure');
    });

    it('should record a failed attempt and operation when the model forwards an abort error part after content', async () => {
      // Arrange
      const controller = new AbortController();
      const abortError = new DOMException(
        'The operation was aborted.',
        'AbortError',
      );
      const baseModel = MockLanguageModel.from({
        doStream: async (opts: { abortSignal?: AbortSignal }) => ({
          stream: new ReadableStream({
            start(streamController) {
              streamController.enqueue({ type: 'stream-start', warnings: [] });
              streamController.enqueue({ type: 'text-start', id: '0' });
              streamController.enqueue({
                type: 'text-delta',
                id: '0',
                delta: 'Hello',
              });
              opts.abortSignal?.addEventListener(
                'abort',
                () => {
                  streamController.enqueue({
                    type: 'error',
                    error: abortError,
                  });
                  streamController.close();
                },
                { once: true },
              );
            },
          }),
        }),
      });
      const model = createRetryableModel({
        model: baseModel,
        retries: [],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      const { stream } = await model.doStream({
        ...MockLanguageModel.callOptions(),
        abortSignal: controller.signal,
      });
      const result = (async () => {
        for await (const part of stream) {
          if (part.type === 'text-delta') controller.abort();
        }
      })();
      await expect(result).rejects.toMatchObject({ name: 'AbortError' });

      // Assert
      const attempts = attemptSpans(exporter);
      expect(attempts.length).toBe(1);
      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe(
        'failure',
      );
      expect(attempts[0]!.attributes['ai_retry.attempt.error.name']).toBe(
        'AbortError',
      );
      const operation = findSpan(exporter, 'ai_retry.doStream');
      expect(operation.attributes['ai_retry.outcome']).toBe('failure');
    });
  });

  describe('embed', () => {
    it('should record telemetry for embedding retries', async () => {
      // Arrange
      const baseModel = MockEmbeddingModel.from(retryableError);
      const fallbackModel = MockEmbeddingModel.from(mockEmbeddings);
      const fallback: ModelRetryable<EmbeddingModel> = (ctx) =>
        isErrorAttempt(ctx.current)
          ? { model: fallbackModel, maxAttempts: 1 }
          : undefined;
      const model = createRetryableModel({
        model: baseModel,
        retries: [fallback],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      await model.doEmbed(MockEmbeddingModel.callOptions());

      // Assert
      const operation = findSpan(exporter, 'ai_retry.doEmbed');
      const attempts = attemptSpans(exporter);
      expect(operation.attributes['gen_ai.operation.name']).toBe('embeddings');
      expect(operation.attributes['ai_retry.attempts']).toBe(2);
      expect(attempts.length).toBe(2);
      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe('retry');
      expect(attempts[1]!.attributes['ai_retry.attempt.outcome']).toBe(
        'success',
      );
    });
  });

  describe('generateImage', () => {
    it('should record telemetry for image generation retries', async () => {
      // Arrange
      const baseModel = MockImageModel.from(retryableError);
      const fallbackModel = MockImageModel.from(mockImageResult);
      const fallback: ModelRetryable<ImageModel> = (ctx) =>
        isErrorAttempt(ctx.current)
          ? { model: fallbackModel, maxAttempts: 1 }
          : undefined;
      const model = createRetryableModel({
        model: baseModel,
        retries: [fallback],
        telemetry: { isEnabled: true, tracer },
      });

      // Act
      await model.doGenerate(MockImageModel.callOptions());

      // Assert
      const operation = findSpan(exporter, 'ai_retry.doGenerate');
      const attempts = attemptSpans(exporter);
      expect(operation.attributes['gen_ai.operation.name']).toBe(
        'generate_content',
      );
      expect(operation.attributes['ai_retry.outcome']).toBe('success');
      expect(operation.attributes['ai_retry.attempts']).toBe(2);
      expect(attempts.length).toBe(2);
      expect(attempts[0]!.attributes['ai_retry.attempt.outcome']).toBe('retry');
      expect(attempts[0]!.attributes['ai_retry.attempt.type']).toBe('error');
      expect(attempts[1]!.attributes['ai_retry.attempt.outcome']).toBe(
        'success',
      );
    });
  });
});
