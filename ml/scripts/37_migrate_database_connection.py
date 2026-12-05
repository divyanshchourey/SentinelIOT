from pathlib import Path
from getpass import getpass
import os
import tempfile

from dotenv import dotenv_values, set_key
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url


ROOT = Path(__file__).resolve().parents[2]

ENV_PATH = ROOT / "SentinelOT" / ".env"

APP_USER = "sentinelot_app"

EXPECTED_TABLES = [
    "users",
    "alerts",
    "bruteforce_alerts",
    "ml_predictions",
    "incidents",
    "devices",
    "notes",
    "audit_log",
    "model_runs",
]


def main():

    print("=" * 65)
    print("SENTINELOT DATABASE CONNECTION MIGRATION")
    print("=" * 65)

    if not ENV_PATH.is_file():
        raise RuntimeError("Environment file not found.")

    config = dotenv_values(ENV_PATH)

    required_keys = [
        "DATABASE_URL",
        "JWT_SECRET",
        "INGEST_KEY",
    ]

    for key in required_keys:
        if not config.get(key):
            raise RuntimeError(f"Missing configuration: {key}")

    old_url = make_url(config["DATABASE_URL"])

    print("\nCURRENT CONFIGURATION")
    print("-" * 60)

    print("Database user:", old_url.username)
    print("Database:", old_url.database)
    print("Host:", old_url.host)
    print("Port:", old_url.port)

    if old_url.database != "sentinelot":
        raise RuntimeError("Unexpected database name.")

    if old_url.username not in ("postgres", APP_USER):
        raise RuntimeError("Unexpected existing database user.")

    password = getpass(
        "\nEnter sentinelot_app database password: "
    )

    confirmation = getpass(
        "Confirm database password: "
    )

    if not password:
        raise RuntimeError("Password cannot be empty.")

    if password != confirmation:
        raise RuntimeError("Passwords do not match.")

    new_url = old_url.set(
        username=APP_USER,
        password=password,
    )

    print("\nTESTING RESTRICTED DATABASE CONNECTION")
    print("-" * 60)

    engine = create_engine(
        new_url,
        pool_pre_ping=True,
        echo=False,
    )

    try:
        with engine.connect() as conn:

            identity = conn.execute(
                text("""
                    SELECT
                        current_user AS username,
                        current_database() AS database
                """)
            ).mappings().one()

            print("Connected user:", identity["username"])
            print("Connected database:", identity["database"])

            if identity["username"] != APP_USER:
                raise RuntimeError("Unexpected connected user.")

            role = conn.execute(
                text("""
                    SELECT
                        rolsuper,
                        rolcreatedb,
                        rolcreaterole,
                        rolreplication,
                        rolbypassrls
                    FROM pg_roles
                    WHERE rolname = current_user
                """)
            ).mappings().one()

            for privilege, enabled in role.items():
                print(f"{privilege}: {enabled}")

                if enabled:
                    raise RuntimeError(
                        f"Unexpected elevated privilege: {privilege}"
                    )

            print("\nTABLE ACCESS VERIFICATION")
            print("-" * 60)

            for table in EXPECTED_TABLES:

                count = conn.execute(
                    text(
                        f'SELECT COUNT(*) FROM public."{table}"'
                    )
                ).scalar_one()

                print(f"{table:<25} {count:>10,}")

            privileges = conn.execute(
                text("""
                    SELECT
                        has_schema_privilege(
                            current_user, 'public', 'CREATE'
                        ) AS schema_create,

                        has_database_privilege(
                            current_user,
                            current_database(),
                            'CREATE'
                        ) AS database_create,

                        has_table_privilege(
                            current_user,
                            'public.ml_predictions',
                            'DELETE'
                        ) AS prediction_delete,

                        has_table_privilege(
                            current_user,
                            'public.ml_predictions',
                            'INSERT'
                        ) AS prediction_insert
                """)
            ).mappings().one()

            print("\nSECURITY VERIFICATION")
            print("-" * 60)

            for key, value in privileges.items():
                print(f"{key}: {value}")

            if (
                privileges["schema_create"]
                or privileges["database_create"]
                or privileges["prediction_delete"]
                or not privileges["prediction_insert"]
            ):
                raise RuntimeError(
                    "Restricted permission verification failed."
                )

    except Exception as exc:
        print("\nDatabase verification failed.")
        print("Error type:", type(exc).__name__)
        print("Environment file was not modified.")
        return 1

    finally:
        engine.dispose()

    print("\nDatabase verification successful.")

    answer = input(
        "Update SentinelOT/.env? Type YES: "
    ).strip()

    if answer != "YES":
        print("Migration cancelled. No changes made.")
        return 0

    new_database_url = new_url.render_as_string(
        hide_password=False
    )

    fd, temporary_name = tempfile.mkstemp(
        prefix=".env_migration_",
        dir=ENV_PATH.parent,
    )

    os.close(fd)

    temporary_path = Path(temporary_name)

    try:

        temporary_path.write_bytes(
            ENV_PATH.read_bytes()
        )

        set_key(
            str(temporary_path),
            "DATABASE_URL",
            new_database_url,
            quote_mode="always",
        )

        set_key(
            str(temporary_path),
            "POSTGRES_USER",
            APP_USER,
            quote_mode="always",
        )

        set_key(
            str(temporary_path),
            "POSTGRES_PASSWORD",
            password,
            quote_mode="always",
        )

        updated = dotenv_values(temporary_path)

        changed_keys = {
            "DATABASE_URL",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
        }

        for key, value in config.items():
            if key not in changed_keys:
                if updated.get(key) != value:
                    raise RuntimeError(
                        f"Unexpected configuration change: {key}"
                    )

        verified_url = make_url(updated["DATABASE_URL"])

        if verified_url.username != APP_USER:
            raise RuntimeError("Database username mismatch.")

        if verified_url.password != password:
            raise RuntimeError("Database password mismatch.")

        if updated.get("POSTGRES_PASSWORD") != password:
            raise RuntimeError("Password configuration mismatch.")

        os.replace(temporary_path, ENV_PATH)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print("\n" + "=" * 65)
    print("DATABASE CONNECTION MIGRATION COMPLETE")
    print("=" * 65)

    print("Database user:", APP_USER)
    print("Database:", new_url.database)
    print("JWT secret preserved: True")
    print("Ingestion key preserved: True")
    print("Existing database records modified: False")
    print("Environment configuration updated: True")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())