# Changelog

## [2.10.1](https://github.com/zirkelc/ai-retry/compare/v2.10.0...v2.10.1) (2027-01-01)


### Bug Fixes

* **telemetry:** align attempt provider names with AI SDK spans ([#103](https://github.com/zirkelc/ai-retry/issues/103)) ([8835f4f](https://github.com/zirkelc/ai-retry/commit/8835f4f173ab44fd0593aead896d532b93850314))


### Miscellaneous Chores

* **deps:** update ai-test-kit to 4.0.0 ([#101](https://github.com/zirkelc/ai-retry/issues/101)) ([b63603b](https://github.com/zirkelc/ai-retry/commit/b63603b6c1fd616c106cdd03d8d78bec5cf6264b))

## [2.10.0](https://github.com/zirkelc/ai-retry/compare/v2.9.1...v2.10.0) (2026-12-11)


### Features

* export the telemetry recorder at ai-retry/internal ([#100](https://github.com/zirkelc/ai-retry/issues/100)) ([fd95489](https://github.com/zirkelc/ai-retry/commit/fd954897bb64d6c580a6f23e8fd55681b4ec5f04))


### Miscellaneous Chores

* **deps:** update the dev dependencies to their latest versions ([#98](https://github.com/zirkelc/ai-retry/issues/98)) ([518b6f1](https://github.com/zirkelc/ai-retry/commit/518b6f17976ea0f1146bfa919b7dfee47629490d))

## [2.9.1](https://github.com/zirkelc/ai-retry/compare/v2.9.0...v2.9.1) (2026-12-10)


### Bug Fixes

* commit a streamText attempt at the result of a tool it ran ([#96](https://github.com/zirkelc/ai-retry/issues/96)) ([9ffce24](https://github.com/zirkelc/ai-retry/commit/9ffce245bfee31e1103cec7772f2984f342a24d6))

## [2.9.0](https://github.com/zirkelc/ai-retry/compare/v2.8.1...v2.9.0) (2026-12-10)


### Features

* export the retry helpers at ai-retry/internal ([#94](https://github.com/zirkelc/ai-retry/issues/94)) ([7762f6f](https://github.com/zirkelc/ai-retry/commit/7762f6f25afe6589c35e3d41e95c95a9f8c5f30e))

## [2.8.1](https://github.com/zirkelc/ai-retry/compare/v2.8.0...v2.8.1) (2026-12-08)


### Bug Fixes

* match retryable stream and gateway errors in error conditions ([#93](https://github.com/zirkelc/ai-retry/issues/93)) ([02309e7](https://github.com/zirkelc/ai-retry/commit/02309e73366be3c052bcaf3d5635ddd12f4d873c))


### Documentation

* use a common badge row and link related packages in the README header ([3f01183](https://github.com/zirkelc/ai-retry/commit/3f01183bd2575222c9765b6575a5f58a21bcc015))

## [2.8.0](https://github.com/zirkelc/ai-retry/compare/v2.7.1...v2.8.0) (2026-10-23)


### Features

* promote call-level retry functions to stable ([#79](https://github.com/zirkelc/ai-retry/issues/79)) ([2f8da5d](https://github.com/zirkelc/ai-retry/commit/2f8da5d0c927dbc1df1e165058c6bf4e7914d269))


### Documentation

* use timeout instead of deadline, update badges and features ([372064c](https://github.com/zirkelc/ai-retry/commit/372064c28e7113db2fa8cb589a1e6095db668b8f))

## [2.7.1](https://github.com/zirkelc/ai-retry/compare/v2.7.0...v2.7.1) (2026-10-08)


### Bug Fixes

* match finishReason() on SDK errors carrying a failure finish reason ([#88](https://github.com/zirkelc/ai-retry/issues/88)) ([54bb298](https://github.com/zirkelc/ai-retry/commit/54bb298be45da95aeb6143e878df2b841e087b41))

## [2.7.0](https://github.com/zirkelc/ai-retry/compare/v2.6.0...v2.7.0) (2026-09-30)


### Features

* add reset 'never' to keep the fallback model for the wrapper's lifetime ([#86](https://github.com/zirkelc/ai-retry/issues/86)) ([ca7549e](https://github.com/zirkelc/ai-retry/commit/ca7549e976098294572cc89c247bc0ce165f91ad))

## [2.6.0](https://github.com/zirkelc/ai-retry/compare/v2.5.0...v2.6.0) (2026-09-30)


### Features

* skip models a wrapped retryable model already tried ([#84](https://github.com/zirkelc/ai-retry/issues/84)) ([55f73dd](https://github.com/zirkelc/ai-retry/commit/55f73dd7a456fe0470230aff00b2507d5fec06b9))

## [2.5.0](https://github.com/zirkelc/ai-retry/compare/v2.4.1...v2.5.0) (2026-09-29)


### Features

* report every terminal failure to onFailure and flag aborts ([#82](https://github.com/zirkelc/ai-retry/issues/82)) ([ae6f207](https://github.com/zirkelc/ai-retry/commit/ae6f20788128f70d3b073088c1f7500e3496f7be))

## [2.4.1](https://github.com/zirkelc/ai-retry/compare/v2.4.0...v2.4.1) (2026-09-29)


### Bug Fixes

* pass aborts through retryable models unchanged ([#80](https://github.com/zirkelc/ai-retry/issues/80)) ([53de931](https://github.com/zirkelc/ai-retry/commit/53de931eed1647333dba3d3db26a7f8226a88197))

## [2.4.0](https://github.com/zirkelc/ai-retry/compare/v2.3.0...v2.4.0) (2026-08-20)


### Features

* call-level retry functions for each AI SDK entry point ([#78](https://github.com/zirkelc/ai-retry/issues/78)) ([2345d0d](https://github.com/zirkelc/ai-retry/commit/2345d0dde74756c485d3874922e26e66cf365db2))


### Documentation

* **README:** add Timeouts section on which deadlines can fail over ([4325a9b](https://github.com/zirkelc/ai-retry/commit/4325a9b4b7e2453ed6c2e4cac7958b82ae1580dc))

## [2.3.0](https://github.com/zirkelc/ai-retry/compare/v2.2.1...v2.3.0) (2026-07-30)


### Features

* **experimental:** outcome callbacks for call-level retry drivers ([#75](https://github.com/zirkelc/ai-retry/issues/75)) ([f1ba945](https://github.com/zirkelc/ai-retry/commit/f1ba945830fa36c7646d6ec6c05838176bfb3e45))

## [2.2.1](https://github.com/zirkelc/ai-retry/compare/v2.2.0...v2.2.1) (2026-07-27)


### Documentation

* **README:** add section on maxRetries for AI SDK functions and usage example ([7d99cb0](https://github.com/zirkelc/ai-retry/commit/7d99cb071a6def464d874ce83f7efdca1d888b01))

## [2.2.0](https://github.com/zirkelc/ai-retry/compare/v2.1.1...v2.2.0) (2026-07-27)


### Features

* experimental call-level streaming retry ([#55](https://github.com/zirkelc/ai-retry/issues/55)) ([1a991e7](https://github.com/zirkelc/ai-retry/commit/1a991e7babc2cbdcc1b76777bf3c807545e45697))


### Documentation

* **examples:** consolidate the experimental streaming examples ([c35c33a](https://github.com/zirkelc/ai-retry/commit/c35c33a40a32a2d7161d9d09dd1c42564d81f96e))
* **examples:** merge the call and stream timeout examples into one ([5d6c85d](https://github.com/zirkelc/ai-retry/commit/5d6c85d0a136ddbe4991206c188d921ba9091c23))
* **examples:** use slowModel/fastModel directly, drop the factory + extra vars ([b4450a7](https://github.com/zirkelc/ai-retry/commit/b4450a715782d461980948f11333fa32a298aa53))

## [2.1.1](https://github.com/zirkelc/ai-retry/compare/v2.1.0...v2.1.1) (2026-07-27)


### Bug Fixes

* **callbacks:** exclude successful attempt from onSuccess attempts ([ecf568f](https://github.com/zirkelc/ai-retry/commit/ecf568f5351b2257c21000d9ddb9d77f0aefc702))


### Tests

* replace removed gateway model id in type test ([c4e471a](https://github.com/zirkelc/ai-retry/commit/c4e471ab7351ff06f670ac8bf851e95744a5bdd4))

## [2.1.0](https://github.com/zirkelc/ai-retry/compare/v2.0.0...v2.1.0) (2026-07-23)


### Features

* **conditions:** add error.isInstance matcher ([c7601d2](https://github.com/zirkelc/ai-retry/commit/c7601d2dd5afa2521736d0a095bee5a5ab205bd6))


### Documentation

* add repo logo and banner assets ([9e09464](https://github.com/zirkelc/ai-retry/commit/9e094646c84fdf5a7797d2ea9dda284fd152f72a))
* document streamText timeout/abort fallback limitation ([f8be475](https://github.com/zirkelc/ai-retry/commit/f8be475971668ac94931c04fb0103675f3a80487))
* tint middle retry glyph as soft accent mid-tone ([5cdcf76](https://github.com/zirkelc/ai-retry/commit/5cdcf76a2820495ecb2bfb9219c74d3951bde542))
* update installation instructions for AI SDK v6 and v7 ([0999696](https://github.com/zirkelc/ai-retry/commit/0999696266384acb096ea30471c9d0b712cdaf37))
* update version compatibility notes for AI SDK ([cb5fd16](https://github.com/zirkelc/ai-retry/commit/cb5fd16302d4ce79f7d4fb758c6deaaa809f5700))


### Miscellaneous Chores

* add FUNDING.yml sponsor button ([6c5fd51](https://github.com/zirkelc/ai-retry/commit/6c5fd51b77970a180298dff4765846648d62855d))

## [2.0.0](https://github.com/zirkelc/ai-retry/compare/v1.11.1...v2.0.0) (2026-06-25)


### ⚠ BREAKING CHANGES

* requires AI SDK v7 (ai@7, @ai-sdk/provider@4, @ai-sdk/provider-utils@5). Release-As: 2.0.0-beta.0

### Features

* AI SDK v7 support ([#68](https://github.com/zirkelc/ai-retry/issues/68)) ([95feb92](https://github.com/zirkelc/ai-retry/commit/95feb92d20583b7a9089b75cae9c70f6dd69f5f0))

## [1.11.1](https://github.com/zirkelc/ai-retry/compare/v1.11.0...v1.11.1) (2026-06-25)


### Documentation

* document AI SDK v7 beta release and install tag ([e5c0ebd](https://github.com/zirkelc/ai-retry/commit/e5c0ebd28163779384327061bc6efa912d0e0a96))


### Tests

* adopt ai-test-kit and refactor test fixtures ([a11c3fb](https://github.com/zirkelc/ai-retry/commit/a11c3fbbee0c5fee46388e64c2365f70e9431f41))
* verify nested and/or/not condition composition ([d7ebee6](https://github.com/zirkelc/ai-retry/commit/d7ebee6ad7d57166cc50a59ba32d7695685d2ef1))


### Miscellaneous Chores

* upgrade ai-test-kit to 2.0.0 ([9f69749](https://github.com/zirkelc/ai-retry/commit/9f6974960051f6418ec3eb73c2890c4312e69e6d))

## [1.11.0](https://github.com/zirkelc/ai-retry/compare/v1.10.0...v1.11.0) (2026-06-17)


### Features

* promote condition-based retryables to the primary API ([298f050](https://github.com/zirkelc/ai-retry/commit/298f050955f842902dca1b8d99ad624bf65fa7e8))

## [1.10.0](https://github.com/zirkelc/ai-retry/compare/v1.9.1...v1.10.0) (2026-06-08)


### Features

* add onFailure callback as counterpart to onSuccess ([#56](https://github.com/zirkelc/ai-retry/issues/56)) ([ffec8d2](https://github.com/zirkelc/ai-retry/commit/ffec8d25261572b17bd6950d618b7fde7c49f572))

## [1.9.1](https://github.com/zirkelc/ai-retry/compare/v1.9.0...v1.9.1) (2026-06-02)


### Bug Fixes

* **stream:** recover mid-stream retry before first content ([956f926](https://github.com/zirkelc/ai-retry/commit/956f92627d5142e6e3d8c08247ba95ef29ed2ca2))


### Documentation

* **readme:** explain stream preamble buffering ([0018a4b](https://github.com/zirkelc/ai-retry/commit/0018a4be66966139129c5391af4f50eee8245059))

## [1.9.0](https://github.com/zirkelc/ai-retry/compare/v1.8.0...v1.9.0) (2026-05-27)


### Features

* **telemetry:** record HTTP status on error spans ([032c6d1](https://github.com/zirkelc/ai-retry/commit/032c6d15de84dfdb80d33211ed65fe343d2eb7ec))

## [1.8.0](https://github.com/zirkelc/ai-retry/compare/v1.7.4...v1.8.0) (2026-05-25)


### Features

* **telemetry:** add OpenTelemetry instrumentation for retries ([ed4647f](https://github.com/zirkelc/ai-retry/commit/ed4647f5ad63598300e9c1e2d6a067e3c9140e52))

## [1.7.4](https://github.com/zirkelc/ai-retry/compare/v1.7.3...v1.7.4) (2026-05-18)


### Bug Fixes

* don't let parent AbortSignal.timeout truncate retry deadlines ([f5ae11c](https://github.com/zirkelc/ai-retry/commit/f5ae11c595cea9c76bdabad09c18a8a769577f43)), closes [#46](https://github.com/zirkelc/ai-retry/issues/46)


### Documentation

* **experimental:** add terminal-action note to every condition helper ([567713c](https://github.com/zirkelc/ai-retry/commit/567713c3c1bd433109f72a749effac184d809082))

## [1.7.3](https://github.com/zirkelc/ai-retry/compare/v1.7.2...v1.7.3) (2026-05-11)


### Bug Fixes

* **experimental:** accept gateway-string fallbacks in conditions ([59c89b1](https://github.com/zirkelc/ai-retry/commit/59c89b15e3acbbe3598ad13cc6095d6c82e6695e))

## [1.7.2](https://github.com/zirkelc/ai-retry/compare/v1.7.1...v1.7.2) (2026-05-11)


### Code Refactoring

* **experimental:** bound result API factory mirroring error ([840913c](https://github.com/zirkelc/ai-retry/commit/840913cc27b9f79e8e4ecf7e33fdff59db3453ca))


### Tests

* **streamText:** cover content-filter finish after streamed content ([f19ce54](https://github.com/zirkelc/ai-retry/commit/f19ce547943d6e5ca926cacc70827ed5bf6d689f))


### Continuous Integration

* **release-please:** switch to manifest config, drop v6 branch ([8ba1a34](https://github.com/zirkelc/ai-retry/commit/8ba1a347d3eefa7e9a595be4212057b959b7415e))

## [1.7.1](https://github.com/zirkelc/ai-retry/compare/v1.7.0...v1.7.1) (2026-05-08)


### Bug Fixes

* surface mid-stream errors as stream parts when no retryable matches ([3d61efd](https://github.com/zirkelc/ai-retry/commit/3d61efd4b0321c3a5d1c28c4c00a1904694ec56e)), closes [#42](https://github.com/zirkelc/ai-retry/issues/42)

## [1.7.0](https://github.com/zirkelc/ai-retry/compare/v1.6.1...v1.7.0) (2026-05-07)


### Features

* **experimental:** add result.finishReason and polish docs ([35f33e8](https://github.com/zirkelc/ai-retry/commit/35f33e86d462ff57c2388f50c364500280eee8c7))
* **experimental:** split conditions into per-model entry points ([7e53903](https://github.com/zirkelc/ai-retry/commit/7e53903d69c4ad4dc83a6f0ffd883c6a0e5b23d1))
* result-based retries for streamText ([7c0270b](https://github.com/zirkelc/ai-retry/commit/7c0270bcd82acfdaf7cd39e67e577eadfbee295e))


### Bug Fixes

* tests ([4bc738f](https://github.com/zirkelc/ai-retry/commit/4bc738f5296e505b6b8ef73591e7fa2484b20aed))

## [1.6.1](https://github.com/zirkelc/ai-retry/compare/v1.6.0...v1.6.1) (2026-05-04)


### Bug Fixes

* skip retry when inbound signal is aborted and retry has no timeout ([814de8e](https://github.com/zirkelc/ai-retry/commit/814de8ed151d0f069d2446a51083818fd87554af))

## [1.6.0](https://github.com/zirkelc/ai-retry/compare/v1.5.0...v1.6.0) (2026-04-28)


### Features

* add experimental composable conditions retryable API ([370bb03](https://github.com/zirkelc/ai-retry/commit/370bb033390abc5907a4f97737216a3690b2cbec))


### Bug Fixes

* ci ([869d918](https://github.com/zirkelc/ai-retry/commit/869d918bfb92fd866a8c7bf9f9b9a0d646d7db35))

## [1.5.0](https://github.com/zirkelc/ai-retry/compare/v1.4.0...v1.5.0) (2026-04-14)


### Features

* allow onRetry to return overrides for the upcoming retry attempt ([9de8f7d](https://github.com/zirkelc/ai-retry/commit/9de8f7d2d7b218bb99bb8d3057af28c779c7759a)), closes [#36](https://github.com/zirkelc/ai-retry/issues/36)


### Bug Fixes

* lint ([6ed96e3](https://github.com/zirkelc/ai-retry/commit/6ed96e3c0c600d3d8e11f01e00eb4520dee6a971))
* lint ci ([73a61f8](https://github.com/zirkelc/ai-retry/commit/73a61f898d22f4a1b6b19d2e84643426f8231970))

## [1.4.0](https://github.com/zirkelc/ai-retry/compare/v1.3.1...v1.4.0) (2026-04-01)


### Features

* add onSuccess callback to expose which model handled the request ([02b0766](https://github.com/zirkelc/ai-retry/commit/02b076690bd372276c09205128826e6fcdff772b)), closes [#31](https://github.com/zirkelc/ai-retry/issues/31)

## [1.3.1](https://github.com/zirkelc/ai-retry/compare/v1.3.0...v1.3.1) (2026-04-01)


### Bug Fixes

* move @ai-sdk/provider to peerDependencies to avoid type conflicts ([2046e09](https://github.com/zirkelc/ai-retry/commit/2046e090fdcbc37b70fd486c04f0af0ef59fd563)), closes [#32](https://github.com/zirkelc/ai-retry/issues/32)

## [1.3.0](https://github.com/zirkelc/ai-retry/compare/v1.2.0...v1.3.0) (2026-02-27)


### Features

* add reryable image model ([9e93d26](https://github.com/zirkelc/ai-retry/commit/9e93d2687b0fd7df4286f9564c602431c23e1473))

## [1.2.0](https://github.com/zirkelc/ai-retry/compare/v1.1.0...v1.2.0) (2026-01-28)


### Features

* add reset option for managing sticky models ([5725c79](https://github.com/zirkelc/ai-retry/commit/5725c79967930566ad623eb41d0bff60b7ecfdca))

## [1.1.0](https://github.com/zirkelc/ai-retry/compare/v1.0.2...v1.1.0) (2026-01-27)


### Features

* add schemaMismatch retryable ([7bcb7a7](https://github.com/zirkelc/ai-retry/commit/7bcb7a718ed061322b0b7c5b34e969d62dde6895))


### Bug Fixes

* add Zod ([aec5f69](https://github.com/zirkelc/ai-retry/commit/aec5f693bf572fa260af2f09183ce2c767f1fb57))
* tests ([d1cda2f](https://github.com/zirkelc/ai-retry/commit/d1cda2f3f9cef1d96fb21c6d6e321511de545c57))

## [1.0.2](https://github.com/zirkelc/ai-retry/compare/v1.0.1...v1.0.2) (2026-01-12)


### Bug Fixes

* do not retry user aborted requests ([02cf1e5](https://github.com/zirkelc/ai-retry/commit/02cf1e558a4cda9a3778110009bcb4a710fd08e9)), closes [#21](https://github.com/zirkelc/ai-retry/issues/21)

## [1.0.1](https://github.com/zirkelc/ai-retry/compare/v1.0.0...v1.0.1) (2025-12-23)


### Bug Fixes

* update readme ([23951c8](https://github.com/zirkelc/ai-retry/commit/23951c8d40ed5210618f81e5bd92ae11b4ba14e7))

## [1.0.0](https://github.com/zirkelc/ai-retry/compare/v0.12.0...v1.0.0) (2025-12-22)


### ⚠ BREAKING CHANGES

* AI SDK v6 upgrade

### Features

* AI SDK v6 upgrade ([01b9c62](https://github.com/zirkelc/ai-retry/commit/01b9c6247439459d44068b1124c2239dd8ebd66d))


### Bug Fixes

* esm only ([8543a89](https://github.com/zirkelc/ai-retry/commit/8543a89b31807b57ef467b773c645f5e1a71fe02))

## [0.12.0](https://github.com/zirkelc/ai-retry/compare/v0.11.0...v0.12.0) (2025-12-10)


### Features

* support ai gateway model strings ([a6ad6a9](https://github.com/zirkelc/ai-retry/commit/a6ad6a9dabfc6ad1ba325a2782a8b12c35924af9))

## [0.11.0](https://github.com/zirkelc/ai-retry/compare/v0.10.3...v0.11.0) (2025-11-30)


### Features

* override call options ([7074aee](https://github.com/zirkelc/ai-retry/commit/7074aee14c3e738bbc6e0461436447bd80016589))

## [0.10.3](https://github.com/zirkelc/ai-retry/compare/v0.10.2...v0.10.3) (2025-11-26)


### Bug Fixes

* support promise&lt;undefined&gt; ([9673c19](https://github.com/zirkelc/ai-retry/commit/9673c19866980b66d94ad378e8d08b963e54cf06))

## [0.10.2](https://github.com/zirkelc/ai-retry/compare/v0.10.1...v0.10.2) (2025-11-26)


### Bug Fixes

* refactor types ([8ecadc4](https://github.com/zirkelc/ai-retry/commit/8ecadc4f3b39da6388080ee0365ef736bc6e5da6))

## [0.10.1](https://github.com/zirkelc/ai-retry/compare/v0.10.0...v0.10.1) (2025-11-24)


### Bug Fixes

* missing types ([24bf204](https://github.com/zirkelc/ai-retry/commit/24bf204489ee4e0d6d1db324ccca4bf6ab7a385f))

## [0.10.0](https://github.com/zirkelc/ai-retry/compare/v0.9.0...v0.10.0) (2025-11-24)


### Features

* disable retries ([5386801](https://github.com/zirkelc/ai-retry/commit/5386801b4545eb7439b9025546bfee4f63c1476e))

## [0.9.0](https://github.com/zirkelc/ai-retry/compare/v0.8.0...v0.9.0) (2025-11-24)


### Features

* add service unavailable retryable ([983774b](https://github.com/zirkelc/ai-retry/commit/983774b1337626689e02e2bf80044dd7361a36b3))

## [0.8.0](https://github.com/zirkelc/ai-retry/compare/v0.7.0...v0.8.0) (2025-11-08)


### Features

* support timeouts in retry attempts ([7c45eda](https://github.com/zirkelc/ai-retry/commit/7c45edafc19be0c3158e128abe7ded5bb6a8308e))

## [0.7.0](https://github.com/zirkelc/ai-retry/compare/v0.6.0...v0.7.0) (2025-10-25)


### Features

* support static retryables with options ([7fafd30](https://github.com/zirkelc/ai-retry/commit/7fafd3035ec3e96078a6a07cf533a82f60de7280))

## [0.6.0](https://github.com/zirkelc/ai-retry/compare/v0.5.1...v0.6.0) (2025-10-23)


### Features

* override `providerOptions` ([67db0e1](https://github.com/zirkelc/ai-retry/commit/67db0e1660174f989956f67b71affb4286154b6c))

## [0.5.1](https://github.com/zirkelc/ai-retry/compare/v0.5.0...v0.5.1) (2025-10-23)


### Bug Fixes

* remove model param for `retryAfterDelay` ([53ecd26](https://github.com/zirkelc/ai-retry/commit/53ecd260f46cb6e3672964ce8098137912cdb1f2))

## [0.5.0](https://github.com/zirkelc/ai-retry/compare/v0.4.1...v0.5.0) (2025-10-21)


### Features

* support exponential backoff for every retryable ([74c9770](https://github.com/zirkelc/ai-retry/commit/74c9770cc89bbf23a353cfe5e2fae1dd1b7d5458))


### Bug Fixes

* rename RetryModel to Retry ([fa96bb3](https://github.com/zirkelc/ai-retry/commit/fa96bb3cd74185d29f68f6370be786bdf5b06083))

## [0.4.1](https://github.com/zirkelc/ai-retry/compare/v0.4.0...v0.4.1) (2025-10-18)


### Bug Fixes

* export utils ([c734bb7](https://github.com/zirkelc/ai-retry/commit/c734bb77eab5cec3d3e014bf008e097b3d00dc2a))

## [0.4.0](https://github.com/zirkelc/ai-retry/compare/v0.3.0...v0.4.0) (2025-10-16)


### Features

* retry with exponential backoff and retry-after headers ([098e50f](https://github.com/zirkelc/ai-retry/commit/098e50fed478c8ee34d6ec6729056b9008be9c53))


### Bug Fixes

* calculate backoff factor ([c0b2d00](https://github.com/zirkelc/ai-retry/commit/c0b2d003d22932f050b7dd8e5238f509e3430bf5))
* up pnpm &gt; v10 ([eabb07e](https://github.com/zirkelc/ai-retry/commit/eabb07edc6ef1fdbf18148c46f3a46f19f0e0ebf))

## [0.3.0](https://github.com/zirkelc/ai-retry/compare/v0.2.0...v0.3.0) (2025-10-15)


### Features

* support retry delays ([d10ee7a](https://github.com/zirkelc/ai-retry/commit/d10ee7a733cd90dc5a67a5068d4ac973ae99765a))


### Bug Fixes

* export types ([5a9f664](https://github.com/zirkelc/ai-retry/commit/5a9f664e64416a72a9e1f527e54fb64f6f61395e))
* timing test ([74e3b2e](https://github.com/zirkelc/ai-retry/commit/74e3b2e0db787a6bd9ecc0846817ae2aed92b2d1))

## [0.2.0](https://github.com/zirkelc/ai-retry/compare/v0.1.1...v0.2.0) (2025-10-06)


### Features

* support embedding models ([9b88e3c](https://github.com/zirkelc/ai-retry/commit/9b88e3c538bf64cae1bd55a0144bf710564261f9))

## [0.1.1](https://github.com/zirkelc/ai-retry/compare/v0.1.0...v0.1.1) (2025-10-03)


### Bug Fixes

* double retry error ([76106e4](https://github.com/zirkelc/ai-retry/commit/76106e40c750b7dfd57798d37ca67801dc214424))
