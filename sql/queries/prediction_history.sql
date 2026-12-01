-- Recent predictions for one symbol and task, one row per candle, next to what really happened.
-- realized_* is NULL while the outcome is not known yet (the newest 1 or 4 candles).
-- If several models predicted the same candle, the live one wins: what the pipeline really said at
-- the time ('batch'), then the active model, then the newest.
-- Params: symbol, interval, task, limit
SELECT open_time, model_version, source, horizon_candles,
       y_pred_label, y_pred_value, y_baseline,
       realized_ret, realized_dir, realized_vol
FROM (
    SELECT DISTINCT ON (p.open_time)
           p.open_time, r.model_version, p.source, p.horizon_candles,
           p.y_pred_label, p.y_pred_value, p.y_baseline,
           o.realized_ret, o.realized_dir, o.realized_vol
    FROM predictions p
    JOIN model_registry r USING (model_id)
    JOIN dim_symbol s ON s.symbol_id = p.symbol_id
    LEFT JOIN outcomes o
           ON o.symbol_id = p.symbol_id AND o.interval = p.interval
          AND o.open_time = p.open_time AND o.horizon_candles = p.horizon_candles
    WHERE s.symbol = %(symbol)s
      AND p.interval = %(interval)s
      AND p.task = %(task)s
    ORDER BY p.open_time DESC, (p.source = 'batch') DESC, r.is_active DESC, p.predicted_at DESC
    LIMIT %(limit)s
) newest
ORDER BY open_time;
