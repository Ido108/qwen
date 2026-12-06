/** Shapes of the /api/oauth/* routes (as weboss) and the /api/llm/* routes (design 7.3, 7.4). */

export type OAuthProvider='gemini'|'openai'|'anthropic'|'xai';
export type LlmProvider='gemini'|'openai'|'anthropic'|'xai'|'kimi';
/** The five "Use your subscription" cards. */
export type ConnectProvider='gemini'|'openai'|'xai'|'antigravity'|'anthropic';
export type AuthMode='oauth'|'apiKey'|'antigravity';

/** One provider in GET /api/oauth/status (weboss buildOauthStatus). */
export type ProviderStatus={
  connected:boolean;usable:boolean;expired:boolean;expiresAt:number|null;hasRefreshToken:boolean;reconnectRequired:boolean;
  lastValidationError:string|null;authMode:'oauth'|'apikey';
  geminiProjectId?:string|null;accountId?:string|null;accountEmail?:string|null;
};
export type AntigravityStatus={
  connected:boolean;reconnectRequired?:boolean;expired?:boolean;refreshable?:boolean;refreshError?:string|null;
  projectId?:string|null;expiresAt?:number|null;source:'browser'|'none';
};
/** GET /api/oauth/status; {} when the status could not be built. */
export type OAuthStatus={antigravity?:AntigravityStatus;openai?:ProviderStatus;anthropic?:ProviderStatus;gemini?:ProviderStatus;xai?:ProviderStatus};

export type OAuthStartResponse={authUrl:string;state:string};
export type OAuthPollResponse={status:'pending'|'completed'|'not_found';success?:boolean;error?:string;projectId?:string|null};
export type OAuthExchangeBody={provider:OAuthProvider;callbackInput:string};
export type OAuthExchangeResponse={success:true;provider:OAuthProvider;mode?:'token'};
export type AntigravityExchangeResponse={success:true;projectId:string;expiresAt:number};
export type OAuthErrorResponse={error:string};
export type XaiDeviceStartResponse={
  ok:true;state:string;userCode:string;verificationUri:string;verificationUriComplete:string;expiresInMs:number;intervalMs:number;
};
export type XaiDevicePollResponse={
  ok:boolean;status:'pending'|'completed'|'denied'|'expired'|'failed'|'not_found';success?:boolean;error?:string;
  retryAfterMs?:number;accountId?:string|null;accountEmail?:string|null;expiresAt?:number;
};
export type SuccessResponse={success:true};

/** GET /api/llm/settings; PUT takes the same shape without keys. */
export type LlmSettings={
  provider:LlmProvider;model:string;authModes:Record<LlmProvider,AuthMode>;reasoning:string;maxOutputTokens:number;
  allowApiKeyFallback:boolean;keys:Record<LlmProvider,boolean>;lastTextModels:Record<string,string>;
};
export type LlmKeyBody={provider:LlmProvider|'openrouter';key:string};
/** One row of GET /api/llm/models?provider=&authMode= */
export type LlmModel={id:string;name:string;reasoningLevels:string[];defaultReasoning:string;maxOutputTokens:number};
export type LlmTestBody={provider?:LlmProvider;model?:string;authMode?:AuthMode};
export type LlmTestResponse={ok:boolean;text:string;model:string;wireModel:string|null;ms:number};
