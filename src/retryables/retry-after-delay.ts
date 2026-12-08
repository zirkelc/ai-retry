import {
  MAX_RETRY_AFTER_MS,
  parseRetryHeaders,
} from '../internal/parse-retry-headers.js';
import type {
  AnyResolvableModel,
  ModelRetryable,
  RetryableOptions,
} from '../types.js';
import {
  getErrorResponseHeaders,
  getErrorStatus,
} from '../internal/error-status.js';
import { isErrorAttempt } from '../internal/guards.js';

/**
 * Retry the current failed attempt with the same model, if the error is retryable.
 * Uses the `Retry-After` or `Retry-After-Ms` headers if present. A stream error
 * has no headers.
 * Otherwise uses the specified `delay` and `backoffFactor` if provided.
 *
 * @deprecated Use the composable condition API from
 * `ai-retry/<family>-model/conditions`:
 * `error.isRetryable(true).retry({ delay, backoffFactor })`.
 * See the [v1 README](https://github.com/zirkelc/ai-retry/blob/v1/README.md)
 * for the old function-style docs.
 */
export function retryAfterDelay<MODEL extends AnyResolvableModel>(
  options: RetryableOptions<MODEL>,
): ModelRetryable<MODEL> {
  return (context) => {
    const { current } = context;

    if (isErrorAttempt(current)) {
      const { error } = current;

      if (getErrorStatus(error)?.isRetryable === true) {
        const model = current.model as unknown as MODEL;

        const headerDelay = parseRetryHeaders(getErrorResponseHeaders(error));
        if (headerDelay !== null) {
          return {
            model,
            ...options,
            delay: Math.min(headerDelay, MAX_RETRY_AFTER_MS),
            backoffFactor: 1, // No backoff when using server-specified delay
          };
        }

        return {
          model,
          ...options,
        };
      }
    }

    return undefined;
  };
}
