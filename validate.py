"""
Business validation of a scored run (no fraud labels needed).

The two business fraud signals act as stand-in labels:
  growth  = growth_rate > 150 % vs the previous 3 hours
  htr     = traffic to an HTR country

Metrics (written to validation_<tag>.csv and the log):
  anomaly_rate         share of rows the model flags (about the contamination)
  rule_rate            share of ALL rows that hit a business rule (baseline)
  precision_rule       share of FLAGGED rows that hit a business rule
  lift                 precision_rule / rule_rate (> 1 means the model finds
                       business-risky rows better than chance; aim for >> 1)
  recall_growth / recall_htr  share of rule rows the model also flagged
  unexplained          flagged rows with no business rule: review these by
                       hand (review_<tag>.csv), they are new patterns or noise

Growth and HTR are also model features, so precision/recall are partly
circular. The weekly manual review of review_<tag>.csv is the real check.
"""
import logging
import os

import config

log = logging.getLogger(__name__)

REVIEW_ROWS = 50


def run(con, tag):
    g = "COALESCE(growth_rate, 0) > %s" % config.HIGH_GROWTH_THRESHOLD
    m = con.execute("""
        SELECT COUNT(*)                                              AS rows,
               SUM(is_anomaly)                                       AS anomalies,
               SUM(rule_hit)                                         AS rule_rows,
               SUM(CASE WHEN is_anomaly = 1 AND rule_hit = 1 THEN 1 ELSE 0 END) AS anomaly_and_rule,
               SUM(CASE WHEN {g} THEN 1 ELSE 0 END)                  AS growth_rows,
               SUM(CASE WHEN {g} AND is_anomaly = 1 THEN 1 ELSE 0 END) AS growth_flagged,
               SUM(htr_flag)                                         AS htr_rows,
               SUM(CASE WHEN htr_flag = 1 AND is_anomaly = 1 THEN 1 ELSE 0 END) AS htr_flagged
        FROM scored
    """.format(g=g)).fetchdf().iloc[0]

    def ratio(a, b):
        return round(float(a) / float(b), 4) if b else None

    rule_rate = ratio(m.rule_rows, m.rows)
    precision = ratio(m.anomaly_and_rule, m.anomalies)
    metrics = [
        ("rows", int(m.rows)),
        ("anomalies", int(m.anomalies)),
        ("anomaly_rate", ratio(m.anomalies, m.rows)),
        ("rule_rate", rule_rate),
        ("precision_rule", precision),
        ("precision_growth", ratio(m.growth_flagged, m.anomalies)),
        ("precision_htr", ratio(m.htr_flagged, m.anomalies)),
        ("lift", round(precision / rule_rate, 2) if precision and rule_rate else None),
        ("recall_rule", ratio(m.anomaly_and_rule, m.rule_rows)),
        ("recall_growth", ratio(m.growth_flagged, m.growth_rows)),
        ("recall_htr", ratio(m.htr_flagged, m.htr_rows)),
        ("unexplained", int(m.anomalies - m.anomaly_and_rule)),
    ]

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    path = os.path.join(config.OUTPUT_DIR, "validation_%s.csv" % tag)
    with open(path, "w") as f:
        f.write("metric,value\n")
        for k, v in metrics:
            f.write("%s,%s\n" % (k, "" if v is None else v))
            log.info("VALIDATION %-17s %s", k, v)

    review = os.path.join(config.OUTPUT_DIR, "review_%s.csv" % tag)
    con.execute("""COPY (SELECT * FROM scored WHERE is_anomaly = 1 AND rule_hit = 0
                         ORDER BY anomaly_score DESC LIMIT %d) TO '%s' (HEADER, DELIMITER ',')"""
                % (REVIEW_ROWS, review))
    log.info("Validation written to %s, manual review list %s", path, review)
    return dict(metrics)
