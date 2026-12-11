import {
  MAX_RETRY_AFTER_MS,
  parseRetryHeaders,
} from '../parse-retry-headers.js';
import type { CallRetryable, CallRetryContext } from '../../call/types.js';
import type {
  AnyResolvableModel,
  Retry,
  RetryTimeout,
  TotalTimeout,
  ModelRetryAttempt,
  ModelRetryable,
  ModelRetryContext,
} from '../../types.js';
import { getErrorResponseHeaders } from '../error-status.js';
import { isErrorAttempt } from '../guards.js';

/**
 * Which retry layer a condition belongs to.
 *
 * - `'model'` — inside `doGenerate`/`doStream`, judging the provider's result
 * - `'call'` — around the entry point, judging the result the caller receives
 *
 * Carried as a tag rather than as the context type itself because the context
 * is a function of `MODEL`, which is only fixed at the individual condition, not
 * at the factory that builds it.
 */
export type RetryLayer = 'model' | 'call';

/**
 * The context a condition of the given layer is evaluated against.
 *
 * `COMMIT` is what a call-level result condition judges, and is ignored by the
 * model layer, which reads the provider's result off the context instead.
 */
export type LayerContext<
  LAYER extends RetryLayer,
  MODEL extends AnyResolvableModel,
  COMMIT = unknown,
> = LAYER extends 'call'
  ? CallRetryContext<MODEL, COMMIT>
  : ModelRetryContext<MODEL>;

/** The retryable a condition of the given layer produces. */
export type LayerRetryable<
  MODEL extends AnyResolvableModel,
  INPUT,
  LAYER extends RetryLayer,
  COMMIT = unknown,
  TIMEOUT extends RetryTimeout = number,
> = LAYER extends 'call'
  ? CallRetryable<MODEL, INPUT, COMMIT, TIMEOUT>
  : ModelRetryable<MODEL, INPUT, TIMEOUT>;

/**
 * Predicate over a retry context. May be sync or async.
 */
export type Predicate<
  MODEL extends AnyResolvableModel,
  LAYER extends RetryLayer = 'model',
  COMMIT = unknown,
> = (ctx: LayerContext<LAYER, MODEL, COMMIT>) => boolean | Promise<boolean>;

/**
 * Argument shape for `Condition.switch`. The target `model` is required;
 * all other `Retry` fields are optional.
 */
export type SwitchTarget<
  MODEL extends AnyResolvableModel,
  INPUT = never,
  TIMEOUT extends RetryTimeout = number,
> = {
  model: MODEL;
} & Omit<Retry<MODEL, INPUT, TIMEOUT>, 'model'>;

/**
 * Argument shape for `Condition.retry`. Same as `Retry` without `model`,
 * since retry reuses the current model.
 */
export type RetryOptions<
  MODEL extends AnyResolvableModel,
  INPUT = never,
  TIMEOUT extends RetryTimeout = number,
> = Omit<Retry<MODEL, INPUT, TIMEOUT>, 'model'>;

/**
 * A predicate over a retry context paired with two terminal actions
 * (`switch`, `retry`) that turn it into a retryable. Compose conditions with
 * `and`, `or`, `not`.
 *
 * `LAYER` decides which context the predicate sees and which retryable the
 * terminal actions produce. It defaults to the model layer, so `Condition<MODEL>`
 * keeps meaning exactly what it always did. Because the two layers' contexts are
 * unrelated types, a condition built for one is rejected by the other's
 * `retries` list rather than silently accepted.
 *
 * `COMMIT` narrows that further within the call layer: it is the result the
 * predicate reads, so a condition written against one entry point's result is
 * rejected by an entry point that cannot produce it. Conditions that never touch
 * the result leave it at `unknown` and fit anywhere. The parameter is
 * contravariant — it reaches the surface only through `predicate` — which is
 * what makes `unknown` the permissive end rather than the restrictive one.
 *
 * @example
 * const cond = httpStatus(429, 503);
 * cond.switch({ model: fallback });
 * cond.retry({ delay: 1000 });
 */
export class Condition<
  MODEL extends AnyResolvableModel,
  LAYER extends RetryLayer = 'model',
  COMMIT = unknown,
> {
  constructor(private readonly predicate: Predicate<MODEL, LAYER, COMMIT>) {}

  /**
   * Run the predicate against a context and resolve to a boolean.
   */
  async evaluate(ctx: LayerContext<LAYER, MODEL, COMMIT>): Promise<boolean> {
    return this.predicate(ctx);
  }

  /**
   * Switch to a different model when the condition matches.
   *
   * `options` is left unbound: its shape depends on which API the resulting
   * retryable is handed to (provider-level call options for a retryable model,
   * the entry point's own arguments for a call-level function), and that is
   * not known here. Writing no `options` produces a retryable every API
   * accepts; writing some checks them against wherever it ends up, which is
   * why an override that belongs to a different entry point is reported at the
   * `retries` list rather than here.
   *
   * @example
   * httpStatus(529).switch({ model: fallback })
   */
  switch<INPUT = never, TIMEOUT extends RetryTimeout = number>(
    target: SwitchTarget<MODEL, INPUT, TIMEOUT>,
  ): LayerRetryable<MODEL, INPUT, LAYER, COMMIT, TIMEOUT> {
    const retryable = async (ctx: LayerContext<LAYER, MODEL, COMMIT>) => {
      if (!(await this.evaluate(ctx))) return undefined;
      return { maxAttempts: 1, ...target };
    };

    return retryable as LayerRetryable<MODEL, INPUT, LAYER, COMMIT, TIMEOUT>;
  }

  /**
   * Retry the same model when the condition matches. Honors
   * `Retry-After` and `Retry-After-Ms` response headers when present,
   * capped at 60 seconds, overriding any provided `delay`. Only an HTTP
   * error has them, or an error that wraps one; a stream error does not.
   *
   * `maxAttempts` defaults to 2 (one original attempt + one retry).
   * Lower values are rejected: `maxAttempts: 1` would count the original
   * failed attempt against the budget and never actually retry. Use
   * `.switch({ model: ... })` if you want a single attempt against a
   * different model.
   *
   * @example
   * error.isRetryable(true).retry({ delay: 1000, backoffFactor: 2 })
   */
  retry<INPUT = never, TIMEOUT extends RetryTimeout = number>(
    options?: RetryOptions<MODEL, INPUT, TIMEOUT>,
  ): LayerRetryable<MODEL, INPUT, LAYER, COMMIT, TIMEOUT> {
    if (options?.maxAttempts !== undefined && options.maxAttempts < 2) {
      throw new Error(
        `Condition.retry() requires maxAttempts >= 2 (got ${options.maxAttempts}); use .switch() for a single attempt against a different model.`,
      );
    }

    const retryable = async (ctx: LayerContext<LAYER, MODEL, COMMIT>) => {
      if (!(await this.evaluate(ctx))) return undefined;

      /**
       * Both layers carry the same two fields here — the attempt's kind and the
       * model it ran against — so the decision reads identically for either.
       */
      const current = (ctx as { current: ModelRetryAttempt<any> }).current;
      const model = current.model as unknown as MODEL;

      if (isErrorAttempt(current)) {
        const headerDelay = parseRetryHeaders(
          getErrorResponseHeaders(current.error),
        );
        if (headerDelay !== null) {
          return {
            maxAttempts: 2,
            ...options,
            delay: Math.min(headerDelay, MAX_RETRY_AFTER_MS),
            backoffFactor: 1,
            model,
          };
        }
      }

      return { maxAttempts: 2, ...options, model };
    };

    return retryable as LayerRetryable<MODEL, INPUT, LAYER, COMMIT, TIMEOUT>;
  }
}
