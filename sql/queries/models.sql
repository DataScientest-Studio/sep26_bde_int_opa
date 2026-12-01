-- Trained models from the registry, newest first. symbol 'ALL' = one shared model for all symbols.
-- Params: task (NULL = every task), active_only (boolean), limit
SELECT r.model_id, r.task, COALESCE(s.symbol, 'ALL') AS symbol, r.interval, r.model_version, r.algo,
       r.feature_set, r.horizon_candles, r.metrics, r.train_start, r.train_end, r.trained_at,
       r.is_active, r.promoted_at
FROM model_registry r
LEFT JOIN dim_symbol s USING (symbol_id)
WHERE (%(task)s::text IS NULL OR r.task = %(task)s)
  AND (NOT %(active_only)s OR r.is_active)
ORDER BY r.trained_at DESC, r.model_id DESC
LIMIT %(limit)s;
