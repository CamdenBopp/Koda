# swift-transformers public adapter contract

Verified against canonical `huggingface/swift-transformers` revision **bd29696aa427a913812c7ef5cb03874633b04bfa** in `/tmp/koda-research/swift-transformers`. Use the SwiftPM **Tokenizers** product and `import Tokenizers`. The public declarations below are API signatures only; no implementation is reproduced. Evidence: [pinned public tokenizer API](https://github.com/huggingface/swift-transformers/blob/bd29696aa427a913812c7ef5cb03874633b04bfa/Sources/Tokenizers/Tokenizer.swift).

## Loading

AutoTokenizer is a public enum used as a static namespace. Its public methods include these exact external labels and defaults:

```swift
static func from(
    modelFolder: URL,
    hubApi: HubApi = .shared,
    strict: Bool = true
) async throws -> Tokenizer

static func from(
    pretrained model: String,
    hubApi: HubApi = .shared,
    strict: Bool = true
) async throws -> Tokenizer

static func from(
    pretrained model: String,
    revision: String,
    hubApi: HubApi = .shared,
    strict: Bool = true
) async throws -> Tokenizer
```

`HubApi` belongs to the Hub module; no explicit Hub import is needed when accepting its default. The returned protocol is `Tokenizers.Tokenizer: Sendable`, suitable for storage as `any Tokenizers.Tokenizer`. Fully qualify this name to distinguish it from an adapter’s own tokenizer protocol. The revision overload exists at this SHA, so there is no API-based reason to change to tag 1.3.0. Tag 1.3.0 was not inspected and is not certified by this note.

## Delegated instance operations

These protocol requirements are available through the existential:

```swift
func encode(text: String) -> [Int]
func encode(text: String, addSpecialTokens: Bool) -> [Int]
func decode(tokens: [Int]) -> String
func decode(tokens: [Int], skipSpecialTokens: Bool) -> String
func tokenize(text: String) -> [String]
func convertTokenToId(_ token: String) -> Int?
func convertTokensToIds(_ tokens: [String]) -> [Int?]
func convertIdToToken(_ id: Int) -> String?
func convertIdsToTokens(_ ids: [Int]) -> [String?]
var bosToken: String? { get }
var bosTokenId: Int? { get }
var eosToken: String? { get }
var eosTokenId: Int? { get }
var unknownToken: String? { get }
var unknownTokenId: Int? { get }
var hasChatTemplate: Bool { get }
```

The one-argument encode includes special tokens; one-argument decode retains special tokens. Prefer explicit flags when adapting another API. Lookup argument labels are intentionally absent. Lookups are optional; avoid forced unwrapping.

## Chat templates

`Message` and `ToolSpec` are public typealiases for `[String: any Sendable]`. `ChatTemplateArgument` is a public enum with cases `literal(String)` and `name(String)`.

```swift
func applyChatTemplate(messages: [Message]) throws -> [Int]
func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int]
func applyChatTemplate(
    messages: [Message],
    tools: [ToolSpec]?,
    additionalContext: [String: any Sendable]?
) throws -> [Int]
func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int]
func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int]
func applyChatTemplate(
    messages: [Message],
    chatTemplate: ChatTemplateArgument?,
    addGenerationPrompt: Bool,
    truncation: Bool,
    maxLength: Int?,
    tools: [ToolSpec]?
) throws -> [Int]
func applyChatTemplate(
    messages: [Message],
    chatTemplate: ChatTemplateArgument?,
    addGenerationPrompt: Bool,
    truncation: Bool,
    maxLength: Int?,
    tools: [ToolSpec]?,
    additionalContext: [String: any Sendable]?
) throws -> [Int]
```

On an existential, pass every argument required by the chosen full-control signature; its protocol requirement supplies no defaults. A straightforward delegation uses nil chatTemplate, explicit addGenerationPrompt, false truncation, nil maxLength, and the adapter’s tools/additionalContext. Convenience overloads enable the generation prompt. Rendering returns token IDs and already suppresses duplicate special-token insertion. Missing templates throw; tool schemas only affect templates that use them. Enforce context limits outside the library.

For a local loader, await `AutoTokenizer.from(modelFolder: directory)` and wrap its returned existential. Local loading requires tokenizer_config.json and tokenizer.json and does not fetch remote assets. Verify local/Hub parity per supported checkpoint; local loading bypasses class-specific wrapper selection at this revision.

This review did not inspect MLXLMCommon, so its protocol conformance and loader signature must be checked separately by that repository’s assigned reviewer. No compilation was performed here.

## License artifact

Copied the repository’s actual root LICENSE unchanged to `~/Koda/ThirdPartyNotices/Swift-Transformers/LICENSE`. This is Apache-2.0 with Hugging Face SAS attribution. The reviewed repository tracks no NOTICE file. Dependency licenses and model/tokenizer asset licenses remain separate.
