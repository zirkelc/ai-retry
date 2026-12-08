import type {
  AnyResolvableModel,
  ModelRetryable,
  RetryableOptions,
} from '../types.js';
import { getErrorStatus } from '../internal/error-status.js';
import { isErrorAttempt } from '../internal/guards.js';

/**
 * Fallback to a different model if the provider returns a service unavailable error.
 * This retryable handles HTTP status code 503 (Service Unavailable), from an
 * HTTP error or from a stream error before any content.
 *
 * @deprecated Use the composable condition API from
 * `ai-retry/<family>-model/conditions`:
 * `httpStatus(503).switch({ model: m })`.
 * See the [v1 README](https://github.com/zirkelc/ai-retry/blob/v1/README.md)
 * for the old function-style docs.
 */
export function serviceUnavailable<MODEL extends AnyResolvableModel>(
  model: MODEL,
  options?: RetryableOptions<MODEL>,
): ModelRetryable<MODEL> {
  return (context) => {
    const { current } = context;

    if (isErrorAttempt(current)) {
      if (getErrorStatus(current.error)?.statusCode === 503) {
        return { model, maxAttempts: 1, ...options };
      }
    }

    return undefined;
  };
}
