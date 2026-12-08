import type {
  AnyResolvableModel,
  ModelRetryable,
  RetryableOptions,
} from '../types.js';
import { getErrorStatus } from '../internal/error-status.js';
import { isErrorAttempt } from '../internal/guards.js';

/**
 * Fallback to a different model if the error is non-retryable: an HTTP error,
 * or a stream error before any content, that its provider marks as not
 * retryable.
 *
 * @deprecated Use the composable condition API from
 * `ai-retry/<family>-model/conditions`:
 * `error.isRetryable(false).switch({ model: m })`.
 * See the [v1 README](https://github.com/zirkelc/ai-retry/blob/v1/README.md)
 * for the old function-style docs.
 */
export function requestNotRetryable<MODEL extends AnyResolvableModel>(
  model: MODEL,
  options?: RetryableOptions<MODEL>,
): ModelRetryable<MODEL> {
  return (context) => {
    const { current } = context;

    if (isErrorAttempt(current)) {
      if (getErrorStatus(current.error)?.isRetryable === false) {
        return { model, maxAttempts: 1, ...options };
      }
    }

    return undefined;
  };
}
