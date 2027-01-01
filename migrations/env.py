from alembic import context
from sqlalchemy import create_engine

from playground.api.database import Base
from playground.api.settings import Settings

# The server passes its address; the alembic command line uses the settings.
engine = create_engine(context.config.get_main_option("sqlalchemy.url") or Settings().database)
with engine.connect() as connection:
    if engine.dialect.name == "sqlite":
        # SQLite changes a table by copying and dropping it. With foreign keys on, dropping runs would delete all progress.
        connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
        connection.commit()
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()
