
import argparse
import getpass
import secrets
from pathlib import Path

from argon2 import PasswordHasher
from dotenv import dotenv_values, set_key
from sqlalchemy import create_engine, text


ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / "SentinelOT" / ".env"

EXPECTED_USERS = {
    "admin": "admin",
    "analyst": "analyst",
    "viewer": "viewer"
}

hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=4,
    hash_len=32,
    salt_len=16
)


def load_configuration():

    if not ENV_PATH.is_file():
        raise FileNotFoundError(".env file not found.")

    config = dotenv_values(ENV_PATH)

    for key in [
        "DATABASE_URL",
        "JWT_SECRET",
        "INGEST_KEY"
    ]:
        if not config.get(key):
            raise RuntimeError(
                f"Missing configuration: {key}"
            )

    return config


def verify_users(engine):

    with engine.connect() as connection:

        rows = connection.execute(
            text("""
                SELECT username, role
                FROM users
                ORDER BY username
            """)
        ).mappings().all()

    actual = {
        row["username"]: row["role"]
        for row in rows
    }

    if actual != EXPECTED_USERS:
        raise RuntimeError(
            "Unexpected account configuration. "
            "Migration stopped."
        )

    print("\nExisting accounts verified.")

    for username, role in actual.items():
        print(f"  {username}: {role}")


def collect_passwords():

    passwords = {}

    for username in EXPECTED_USERS:

        while True:

            print(f"\nConfigure password for: {username}")

            password = getpass.getpass(
                "New password: "
            )

            if len(password) < 16:
                print(
                    "Use at least 16 characters."
                )
                continue

            if len(password) > 128:
                print(
                    "Maximum length is 128 characters."
                )
                continue

            if password in passwords.values():
                print(
                    "Use a different password "
                    "for every account."
                )
                continue

            confirmation = getpass.getpass(
                "Confirm password: "
            )

            if password != confirmation:
                print("Passwords do not match.")
                continue

            passwords[username] = password
            break

    return passwords


def migrate_passwords(engine, passwords):

    hashes = {}

    for username, password in passwords.items():

        encoded = hasher.hash(password)

        if not hasher.verify(encoded, password):
            raise RuntimeError(
                "Password hash verification failed."
            )

        hashes[username] = encoded

    with engine.begin() as connection:

        for username, encoded in hashes.items():

            result = connection.execute(
                text("""
                    UPDATE users
                    SET password_hash = :password_hash
                    WHERE username = :username
                      AND role = :role
                """),
                {
                    "password_hash": encoded,
                    "username": username,
                    "role": EXPECTED_USERS[username]
                }
            )

            if result.rowcount != 1:
                raise RuntimeError(
                    f"Account update failed: {username}"
                )

    print("\nAll three password hashes updated.")


def rotate_secrets():

    for key in ["JWT_SECRET", "INGEST_KEY"]:

        value = secrets.token_hex(32)

        success, _, _ = set_key(
            str(ENV_PATH),
            key,
            value,
            quote_mode="always"
        )

        if not success:
            raise RuntimeError(
                f"Secret rotation failed: {key}"
            )

        print(f"{key}: rotated successfully")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 65)
    print("SENTINELOT CREDENTIAL MIGRATION")
    print("=" * 65)

    config = load_configuration()

    engine = create_engine(
        config["DATABASE_URL"],
        pool_pre_ping=True
    )

    try:

        verify_users(engine)

        print("\nConfiguration verified.")
        print(
            "JWT_SECRET length:",
            len(config["JWT_SECRET"])
        )
        print(
            "INGEST_KEY length:",
            len(config["INGEST_KEY"])
        )

        if not args.apply:

            print("\nDRY RUN COMPLETE")
            print("No database records modified.")
            print("No secrets modified.")
            return

        print("\nWARNING:")
        print("Existing account passwords will change.")
        print("Existing JWT sessions will become invalid.")
        print("Detector ingestion key will change.")

        confirmation = input(
            "\nType MIGRATE to continue: "
        )

        if confirmation != "MIGRATE":
            print("Migration cancelled.")
            return

        passwords = collect_passwords()

        migrate_passwords(engine, passwords)

        passwords.clear()

        rotate_secrets()

        print("\n" + "=" * 65)
        print("CREDENTIAL MIGRATION COMPLETE")
        print("=" * 65)

        print("Accounts preserved: 3")
        print("Roles preserved: 3")
        print("Password hashing: Argon2id")
        print("JWT secret rotated.")
        print("Ingestion key rotated.")
        print("PostgreSQL password unchanged.")
        print("ML models unchanged.")
        print("ML thresholds unchanged.")

    finally:

        engine.dispose()


if __name__ == "__main__":
    main()
