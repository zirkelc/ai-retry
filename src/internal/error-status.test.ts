import { GatewayRateLimitError } from '@ai-sdk/gateway';
import { createProviderStreamError } from '@ai-sdk/provider-utils';
import { APICallError, StreamProviderError } from 'ai';
import { describe, expect, it } from 'vitest';
import {
  getMatchableMessage,
  getErrorResponseHeaders,
  getErrorStatus,
} from './error-status.js';

const apiCallError = (
  options: { statusCode?: number; isRetryable?: boolean } = {},
) =>
  new APICallError({
    message: 'api call failed',
    url: 'https://example.com',
    requestBodyValues: {},
    responseHeaders: { 'retry-after': '3' },
    ...options,
  });

describe('getErrorStatus', () => {
  it('should read an APICallError', () => {
    // Arrange
    const error = apiCallError({ statusCode: 503, isRetryable: true });

    // Act
    const status = getErrorStatus(error);

    // Assert
    expect(status).toEqual({ statusCode: 503, isRetryable: true });
  });

  it('should read a provider stream error, which is a plain object', () => {
    // Arrange
    const error = createProviderStreamError({
      message: 'server error',
      statusCode: 500,
      isRetryable: true,
      data: undefined,
    });

    // Act
    const status = getErrorStatus(error);

    // Assert
    expect(status).toEqual({ statusCode: 500, isRetryable: true });
  });

  it('should read a StreamProviderError', () => {
    // Arrange
    const error = new StreamProviderError({
      message: 'server error',
      statusCode: 400,
      isRetryable: false,
      data: undefined,
    });

    // Act
    const status = getErrorStatus(error);

    // Assert
    expect(status).toEqual({ statusCode: 400, isRetryable: false });
  });

  it('should read a GatewayError', () => {
    // Arrange
    const error = new GatewayRateLimitError({ message: 'rate limited' });

    // Act
    const status = getErrorStatus(error);

    // Assert
    expect(status).toEqual({ statusCode: 429, isRetryable: true });
  });

  it('should leave a field undefined when the error does not carry it', () => {
    // Arrange
    const error = createProviderStreamError({
      message: 'server error',
      data: undefined,
    });

    // Act
    const status = getErrorStatus(error);

    // Assert
    expect(status).toEqual({ statusCode: undefined, isRetryable: undefined });
  });

  it('should read the fields of an error without a marker', () => {
    // Arrange: a stream error decoded from JSON, such as one that an AI
    // Gateway model forwards, has the fields but lost its marker.
    const decoded = JSON.parse(
      JSON.stringify(
        createProviderStreamError({
          message: 'server error',
          statusCode: 500,
          isRetryable: true,
          data: undefined,
        }),
      ),
    );

    // Act
    const status = getErrorStatus(decoded);

    // Assert
    expect(status).toEqual({ statusCode: 500, isRetryable: true });
  });

  it('should ignore a field of the wrong type', () => {
    // Act
    const status = getErrorStatus({ statusCode: '500', isRetryable: 'yes' });

    // Assert
    expect(status).toEqual({ statusCode: undefined, isRetryable: undefined });
  });
});

describe('getMatchableMessage', () => {
  it('should read the message of an Error', () => {
    // Act
    const message = getMatchableMessage(new Error('boom'));

    // Assert
    expect(message).toBe('boom');
  });

  it('should read the message of a provider stream error', () => {
    // Arrange
    const error = createProviderStreamError({
      message: 'server error',
      data: undefined,
    });

    // Act
    const message = getMatchableMessage(error);

    // Assert
    expect(message).toBe('server error');
  });

  it('should read the message of an error without a marker', () => {
    // Act
    const message = getMatchableMessage({ message: 'server error' });

    // Assert
    expect(message).toBe('server error');
  });
});

describe('getErrorResponseHeaders', () => {
  it('should read the headers of an APICallError', () => {
    // Act
    const headers = getErrorResponseHeaders(apiCallError());

    // Assert
    expect(headers).toEqual({ 'retry-after': '3' });
  });

  it('should read the headers of an APICallError that caused the error', () => {
    // Arrange
    const error = new GatewayRateLimitError({
      message: 'rate limited',
      cause: apiCallError({ statusCode: 429 }),
    });

    // Act
    const headers = getErrorResponseHeaders(error);

    // Assert
    expect(headers).toEqual({ 'retry-after': '3' });
  });

  it('should not read headers from a stream error', () => {
    // Arrange
    const error = new StreamProviderError({
      message: 'server error',
      statusCode: 500,
      data: undefined,
    });

    // Act
    const headers = getErrorResponseHeaders(error);

    // Assert
    expect(headers).toBeUndefined();
  });
});
