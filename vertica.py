"""
Steps 5 and 9: load an exported CSV into Vertica with vsql COPY.

Same approach as the old loader (vsql + VERTICA_* env vars from
setVerticaEnv.sh) with two changes:
  * the password is passed through the VSQL_PASSWORD environment variable,
    never printed and never on the command line (visible in `ps`);
  * it loads the CSV file directly, so a 3-month training run never has to
    sit in memory as one DataFrame.
If you prefer your existing insert script, set LOAD_TO_VERTICA = False in
config.py and point it at the CSVs in OUTPUT_DIR.
"""
import logging
import os
import subprocess
import tempfile

log = logging.getLogger(__name__)

VSQL_PATH = "/opt/vertica/bin/vsql"


def load_csv(csv_path, table, timeout=3600):
    for var in ("VERTICA_HOST", "VERTICA_DBNAME", "VERTICA_UNAME", "VERTICA_PASSW"):
        if not os.environ.get(var):
            raise RuntimeError("Missing environment variable %s (source setVerticaEnv.sh)" % var)

    with open(csv_path) as f:
        columns = f.readline().strip()          # header row = target column names

    sql = ("COPY {t} ({c}) FROM LOCAL '{p}' DELIMITER ',' ENCLOSED BY '\"' SKIP 1 NULL '' "
           "REJECTED DATA AS TABLE {t}_REJECTED;\nCOMMIT;\n").format(t=table, c=columns, p=csv_path)

    env = dict(os.environ, VSQL_PASSWORD=os.environ["VERTICA_PASSW"])
    with tempfile.NamedTemporaryFile("w", suffix=".sql", delete=False) as f:
        f.write(sql)
        sql_file = f.name
    try:
        cmd = [VSQL_PATH, "-h", env["VERTICA_HOST"], "-d", env["VERTICA_DBNAME"],
               "-U", env["VERTICA_UNAME"], "-v", "ON_ERROR_STOP=on", "-f", sql_file]
        log.info("Loading %s into %s", csv_path, table)
        res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             universal_newlines=True, timeout=timeout)
        if res.stdout:
            log.info("vsql: %s", res.stdout.strip())
        if res.returncode != 0:
            raise RuntimeError("vsql failed (%d): %s" % (res.returncode, res.stderr.strip()))
    finally:
        os.remove(sql_file)
    log.info("Loaded %s into %s", csv_path, table)
