import { APICallError } from 'ai';
import { isObject } from './guards.js';

/**
 * The retry metadata that an error carries: its HTTP status code and whether
 * its provider marks it as retryable. A field is `undefined` when the error
 * does not carry it.
 */
export type ErrorStatus = {
  readonly statusCode: number | undefined;
  readonly isRetryable: boolean | undefined;
};

/**
 * Read the status code and the retryable flag from an error. These AI SDK
 * error types carry both fields:
 *
 * - `APICallError`: the HTTP request failed before a response stream started.
 * - A provider stream error: the provider sent an error event inside a stream.
 *   This is what a model sees below `streamText`. It is a plain object, not an
 *   `Error`.
 * - `StreamProviderError`: the same event after `streamText` normalized it.
 *   This is what a call-level condition sees.
 * - `GatewayError`: any failure of an AI Gateway model, including its HTTP
 *   errors, which the gateway wraps.
 *
 * The fields are read from any object, not only from these types. The type
 * markers of the AI SDK do not survive JSON, so a stream error that an AI
 * Gateway model forwards has the fields but no marker. No other AI SDK error
 * uses the two names for something else. A field of another type than the
 * expected one counts as missing.
 *
 * The two layers can read different values for one stream error. A model
 * reads the fields as the provider set them, so a field the provider left out
 * is `undefined`. `streamText` fills in what the provider left out before a
 * call-level condition reads it: it infers a status code from some messages,
 * and it sets the retryable flag from the status code, `false` when there is
 * no status code.
 */
export function getErrorStatus(error: unknown): ErrorStatus | undefined {
  if (!isObject(error)) return undefined;
  const { statusCode, isRetryable } = error;
  return {
    statusCode: typeof statusCode === 'number' ? statusCode : undefined,
    isRetryable: typeof isRetryable === 'boolean' ? isRetryable : undefined,
  };
}

/**
 * Read the message that a message condition matches: the message of an
 * `Error`, or of any object with a string `message`, such as a provider stream
 * error, which is a plain object.
 */
export function getMatchableMessage(error: unknown): string | undefined {
  if (error instanceof Error) return error.message;
  if (isObject(error) && typeof error.message === 'string') {
    return error.message;
  }
  return undefined;
}

/**
 * Read the HTTP response headers of an error, which hold the server's retry
 * delay. Only an `APICallError` has them. An error that wraps one, such as a
 * `GatewayError`, gives the headers of its cause, as the AI SDK's own retry
 * does. A stream error has no headers: the response that carried it had
 * already started.
 */
export function getErrorResponseHeaders(
  error: unknown,
): Record<string, string> | undefined {
  if (APICallError.isInstance(error)) return error.responseHeaders;
  if (isObject(error) && APICallError.isInstance(error.cause)) {
    return error.cause.responseHeaders;
  }
  return undefined;
}
