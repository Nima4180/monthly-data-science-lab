-- Data contract: independent synthetic event rows, no real claim records.
-- Remove exact duplicate rows before excluding conflicting identities.
CREATE TEMP VIEW deduplicated AS SELECT DISTINCT * FROM raw_claims;
CREATE TEMP VIEW flagged AS
SELECT *,
       CASE WHEN claim_id IS NULL OR claim_id NOT LIKE 'SYN-%'
         OR provider_id IS NULL OR provider_id NOT LIKE 'SIM-P%'
         OR submitted_at IS NULL OR date(submitted_at) IS NULL
         OR CAST(strftime('%m', submitted_at) AS INTEGER) != month
         OR strftime('%Y', submitted_at) != '2025'
         OR month IS NULL OR month NOT BETWEEN 1 AND 12
         OR amount IS NULL OR amount <= 0
         OR service_units IS NULL OR service_units < 1
         OR submission_lag IS NULL OR submission_lag < 0
         OR prior_claims_30d IS NULL OR prior_claims_30d < 0
         OR prior_corrections IS NULL OR prior_corrections < 0
         OR document_gaps IS NULL OR document_gaps NOT BETWEEN 0 AND 3
         OR channel IS NULL OR channel NOT IN ('portal','batch','manual')
         OR simulated_irregularity IS NULL OR simulated_irregularity NOT IN (0,1)
         THEN 1 ELSE 0 END AS invalid
FROM deduplicated;
CREATE TEMP VIEW clean AS
SELECT f.* FROM flagged f
WHERE f.invalid=0 AND f.claim_id IN
  (SELECT claim_id FROM deduplicated GROUP BY claim_id HAVING COUNT(*)=1);
