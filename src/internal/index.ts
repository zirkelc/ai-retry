/**
 * The helpers that the retry layers of `ai-retry` are built from, for packages
 * that build their own retry layer on top of `ai-retry`.
 *
 * They are not a designed API. Their names and signatures follow the needs of
 * `ai-retry` itself and can change in a minor release. A package that imports
 * from here must depend on a compatible minor version of `ai-retry`.
 */

// Retry decisions: which model comes next for an error or a result.
export { evaluateError, type ErrorAttemptLike } from './evaluate-error.js';
export {
  findRetryModel,
  type RetriesLike,
  type RetryContextLike,
} from './find-retry-model.js';

// Waiting before a retry: backoff, `retry-after` headers, abortable waits.
export { resolveBackoffDelay } from './resolve-backoff-delay.js';
export {
  MAX_RETRY_AFTER_MS,
  parseRetryHeaders,
} from './parse-retry-headers.js';
export { isCallAbort, waitBeforeRetry } from './retry-signal.js';

// Call options of a retry.
export { mergeLanguageModelCallOptions } from './merge-retry-call-options.js';

// Models: gateway strings to instances.
export {
  resolveLanguageModel,
  resolveModel,
  type GatewayResolver,
} from './resolve-model.js';

// Telemetry: the OpenTelemetry spans of one operation and its attempts.
export {
  createRetryTelemetry,
  type AttemptEnd,
  type AttemptOutcome,
  type AttemptStart,
  type GenAiOperation,
  type OperationEnd,
  type OperationInfo,
  type OperationOutcome,
  type RetryTelemetry,
} from './telemetry.js';
export { totalTimeoutMs } from './retry-timeout.js';

// Guards for errors, models and stream parts.
export {
  isAbortError,
  isLanguageModel,
  isModel,
  isStreamContentPart,
  isTimeoutError,
} from './guards.js';
