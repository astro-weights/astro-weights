Reading an API key from `api_key_env` / `--api-key-env` goes through one helper; errors name the variable, never the key. `HttpBackend` no longer shows `api_key` in its repr.
