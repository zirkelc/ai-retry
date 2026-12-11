import type {
  AnyResolvableModel,
  ModelRetryable,
  RetryableOptions,
} from '../types.js';
import { getErrorStatus } from '../internal/error-status.js';
import { isErrorAttempt, isObject, isString } from '../internal/guards.js';

/**
 * Fallback to a different model if the provider returns an overloaded error.
 * This retryable handles the following cases:
 * - Status code 529, from an HTTP error or from a stream error before any content
 * - Response with `type: "overloaded_error"`
 * - Response with a `message` containing "overloaded"
 *
 * @deprecated Use the composable condition API from
 * `ai-retry/<family>-model/conditions`:
 * `httpStatus(529).switch({ model: m })`.
 * See the [v1 README](https://github.com/zirkelc/ai-retry/blob/v1/README.md)
 * for the old function-style docs.
 */
export function serviceOverloaded<MODEL extends AnyResolvableModel>(
  model: MODEL,
  options?: RetryableOptions<MODEL>,
): ModelRetryable<MODEL> {
  return (context) => {
    const { current } = context;

    if (isErrorAttempt(current)) {
      const { error } = current;

      if (getErrorStatus(error)?.statusCode === 529) {
        return { model, maxAttempts: 1, ...options };
      }

      if (isObject(error)) {
        if (
          (isString(error.type) && error.type === 'overloaded_error') ||
          (isString(error.message) &&
            error.message.toLowerCase().includes('overloaded'))
        ) {
          return { model, maxAttempts: 1, ...options };
        }
      }
    }

    return undefined;
  };
}
