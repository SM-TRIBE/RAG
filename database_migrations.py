"""
Database migration system for schema updates and data migrations.
"""

import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.orm import sessionmaker
from database_models import Base
from database_manager import DatabaseManager


class MigrationManager:
    """Manages database migrations and schema updates."""
    
    def __init__(self, database_url: str = "sqlite:///./document_database.db"):
        """Initialize migration manager."""
        self.database_url = database_url
        self.engine = create_engine(database_url, echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.migrations_table = "schema_migrations"
        
        # Create migrations table if it doesn't exist
        self._create_migrations_table()
    
    def _create_migrations_table(self):
        """Create migrations tracking table."""
        with self.engine.connect() as conn:
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS {self.migrations_table} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    migration_name TEXT UNIQUE NOT NULL,
                    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    description TEXT
                )
            """))
            conn.commit()
    
    def get_applied_migrations(self) -> List[str]:
        """Get list of applied migrations."""
        with self.engine.connect() as conn:
            result = conn.execute(text(f"SELECT migration_name FROM {self.migrations_table} ORDER BY applied_at"))
            return [row[0] for row in result.fetchall()]
    
    def mark_migration_applied(self, migration_name: str, description: str = ""):
        """Mark a migration as applied."""
        with self.engine.connect() as conn:
            conn.execute(text(f"""
                INSERT OR IGNORE INTO {self.migrations_table} (migration_name, description)
                VALUES (:name, :desc)
            """), {"name": migration_name, "desc": description})
            conn.commit()
    
    def run_migration(self, migration_name: str, migration_sql: str, description: str = ""):
        """Run a single migration."""
        applied_migrations = self.get_applied_migrations()
        
        if migration_name in applied_migrations:
            print(f"Migration {migration_name} already applied, skipping...")
            return True
        
        try:
            print(f"Running migration: {migration_name}")
            
            with self.engine.connect() as conn:
                # Split SQL into individual statements for SQLite
                statements = [stmt.strip() for stmt in migration_sql.split(';') if stmt.strip()]
                
                for statement in statements:
                    if statement:
                        try:
                            conn.execute(text(statement))
                        except Exception as e:
                            # Skip if index already exists or table already exists
                            if "already exists" in str(e).lower():
                                print(f"  Skipping (already exists): {statement[:50]}...")
                                continue
                            else:
                                raise e
                
                conn.commit()
            
            # Mark as applied
            self.mark_migration_applied(migration_name, description)
            print(f"✅ Migration {migration_name} applied successfully")
            return True
            
        except Exception as e:
            print(f"❌ Migration {migration_name} failed: {str(e)}")
            return False
    
    def run_all_migrations(self):
        """Run all pending migrations."""
        print("Starting database migrations...")
        
        # Migration 1: Initial schema - create tables first
        self.run_migration(
            "001_initial_schema",
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                upload_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_modified TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                processing_status TEXT DEFAULT 'pending',
                processing_error TEXT,
                metadata_json TEXT,
                is_active BOOLEAN DEFAULT 1
            );
            
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                content_length INTEGER NOT NULL,
                chunk_hash TEXT,
                embedding_vector TEXT,
                embedding_model TEXT,
                metadata_json TEXT,
                created_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            );
            
            CREATE TABLE IF NOT EXISTS search_index (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_id INTEGER NOT NULL,
                word TEXT NOT NULL,
                word_position INTEGER DEFAULT 0,
                word_frequency INTEGER DEFAULT 1,
                is_stop_word BOOLEAN DEFAULT 0,
                created_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id),
                FOREIGN KEY (chunk_id) REFERENCES document_chunks(id)
            );
            """,
            "Initial database schema creation"
        )
        
        # Migration 2: Add indexes for performance
        self.run_migration(
            "002_add_performance_indexes",
            """
            CREATE INDEX IF NOT EXISTS idx_documents_upload_timestamp ON documents(upload_timestamp);
            CREATE INDEX IF NOT EXISTS idx_documents_processing_status ON documents(processing_status);
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON document_chunks(document_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_created_timestamp ON document_chunks(created_timestamp);
            CREATE INDEX IF NOT EXISTS idx_search_word_frequency ON search_index(word_frequency);
            """,
            "Add performance indexes"
        )
        
        # Migration 3: Add document collections support
        self.run_migration(
            "003_document_collections",
            """
            CREATE TABLE IF NOT EXISTS document_collections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                created_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_modified TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                is_active BOOLEAN DEFAULT 1,
                metadata_json TEXT
            );
            
            CREATE TABLE IF NOT EXISTS collection_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                collection_id INTEGER NOT NULL,
                document_id INTEGER NOT NULL,
                added_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (collection_id) REFERENCES document_collections(id),
                FOREIGN KEY (document_id) REFERENCES documents(id),
                UNIQUE(collection_id, document_id)
            );
            
            CREATE INDEX IF NOT EXISTS idx_collection_name ON document_collections(name);
            CREATE INDEX IF NOT EXISTS idx_collection_doc ON collection_documents(collection_id, document_id);
            """,
            "Add document collections support"
        )
        
        # Migration 4: Add processing logs
        self.run_migration(
            "004_processing_logs",
            """
            CREATE TABLE IF NOT EXISTS processing_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                operation TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT,
                processing_time_ms INTEGER,
                created_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata_json TEXT,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            );
            
            CREATE INDEX IF NOT EXISTS idx_processing_document_operation ON processing_logs(document_id, operation);
            CREATE INDEX IF NOT EXISTS idx_processing_timestamp ON processing_logs(created_timestamp);
            CREATE INDEX IF NOT EXISTS idx_processing_status ON processing_logs(status);
            """,
            "Add processing logs table"
        )
        
        # Migration 5: Add system configuration
        self.run_migration(
            "005_system_config",
            """
            CREATE TABLE IF NOT EXISTS system_config (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                config_key TEXT UNIQUE NOT NULL,
                config_value TEXT NOT NULL,
                config_type TEXT DEFAULT 'string',
                description TEXT,
                created_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_modified TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_config_key ON system_config(config_key);
            """,
            "Add system configuration table"
        )
        
        # Migration 6: Add embedding support
        self.run_migration(
            "006_embedding_support",
            """
            ALTER TABLE document_chunks ADD COLUMN embedding_vector TEXT;
            ALTER TABLE document_chunks ADD COLUMN embedding_model TEXT;
            """,
            "Add embedding support to document chunks"
        )
        
        # Migration 7: Add metadata JSON support
        self.run_migration(
            "007_metadata_json",
            """
            ALTER TABLE documents ADD COLUMN metadata_json TEXT;
            ALTER TABLE document_chunks ADD COLUMN metadata_json TEXT;
            """,
            "Add JSON metadata support"
        )
        
        # Migration 8: Add soft delete support
        self.run_migration(
            "008_soft_delete",
            """
            ALTER TABLE documents ADD COLUMN is_active BOOLEAN DEFAULT 1;
            ALTER TABLE document_collections ADD COLUMN is_active BOOLEAN DEFAULT 1;
            """,
            "Add soft delete support"
        )
        
        # Migration 9: Add chunk hash for deduplication
        self.run_migration(
            "009_chunk_deduplication",
            """
            ALTER TABLE document_chunks ADD COLUMN chunk_hash TEXT;
            CREATE INDEX IF NOT EXISTS idx_chunk_hash ON document_chunks(chunk_hash);
            """,
            "Add chunk hash for deduplication"
        )
        
        # Migration 10: Add word position tracking
        self.run_migration(
            "010_word_position_tracking",
            """
            ALTER TABLE search_index ADD COLUMN word_position INTEGER DEFAULT 0;
            ALTER TABLE search_index ADD COLUMN is_stop_word BOOLEAN DEFAULT 0;
            """,
            "Add word position tracking and stop word detection"
        )
        
        print("✅ All migrations completed successfully")
    
    def rollback_migration(self, migration_name: str):
        """Rollback a specific migration (if supported)."""
        print(f"Rolling back migration: {migration_name}")
        
        # Note: SQLite doesn't support DROP COLUMN easily, so rollbacks are limited
        # For production systems, consider using a more robust migration system like Alembic
        
        if migration_name == "010_word_position_tracking":
            print("Rollback not supported for this migration")
            return False
        elif migration_name == "009_chunk_deduplication":
            print("Rollback not supported for this migration")
            return False
        # Add more rollback logic as needed
        
        print(f"❌ Rollback not supported for migration: {migration_name}")
        return False
    
    def get_database_version(self) -> str:
        """Get current database version."""
        applied_migrations = self.get_applied_migrations()
        if not applied_migrations:
            return "0.0.0"
        
        # Return the latest migration name as version
        return applied_migrations[-1]
    
    def check_database_health(self) -> Dict[str, Any]:
        """Check database health and integrity."""
        health_status = {
            "status": "healthy",
            "issues": [],
            "tables": {},
            "migrations": {
                "applied": len(self.get_applied_migrations()),
                "latest": self.get_database_version()
            }
        }
        
        try:
            # Check if all expected tables exist
            inspector = inspect(self.engine)
            existing_tables = inspector.get_table_names()
            
            expected_tables = [
                "documents", "document_chunks", "search_index", 
                "document_collections", "collection_documents",
                "processing_logs", "system_config", "schema_migrations"
            ]
            
            for table in expected_tables:
                if table in existing_tables:
                    # Get table info
                    columns = inspector.get_columns(table)
                    health_status["tables"][table] = {
                        "exists": True,
                        "columns": len(columns)
                    }
                else:
                    health_status["tables"][table] = {"exists": False}
                    health_status["issues"].append(f"Missing table: {table}")
            
            # Check for data integrity issues
            with self.engine.connect() as conn:
                # Check for orphaned chunks
                orphaned_chunks = conn.execute(text("""
                    SELECT COUNT(*) FROM document_chunks dc 
                    LEFT JOIN documents d ON dc.document_id = d.id 
                    WHERE d.id IS NULL
                """)).scalar()
                
                if orphaned_chunks > 0:
                    health_status["issues"].append(f"Found {orphaned_chunks} orphaned chunks")
                
                # Check for orphaned search entries
                orphaned_search = conn.execute(text("""
                    SELECT COUNT(*) FROM search_index si 
                    LEFT JOIN document_chunks dc ON si.chunk_id = dc.id 
                    WHERE dc.id IS NULL
                """)).scalar()
                
                if orphaned_search > 0:
                    health_status["issues"].append(f"Found {orphaned_search} orphaned search entries")
            
            if health_status["issues"]:
                health_status["status"] = "unhealthy"
            
        except Exception as e:
            health_status["status"] = "error"
            health_status["issues"].append(f"Health check failed: {str(e)}")
        
        return health_status
    
    def backup_database(self, backup_path: str) -> bool:
        """Create a backup of the database."""
        try:
            import shutil
            
            # For SQLite, we can simply copy the database file
            if self.database_url.startswith("sqlite:///"):
                db_path = self.database_url.replace("sqlite:///", "")
                shutil.copy2(db_path, backup_path)
                print(f"✅ Database backed up to {backup_path}")
                return True
            else:
                print("❌ Backup not supported for this database type")
                return False
                
        except Exception as e:
            print(f"❌ Backup failed: {str(e)}")
            return False
    
    def restore_database(self, backup_path: str) -> bool:
        """Restore database from backup."""
        try:
            import shutil
            
            # For SQLite, we can simply copy the backup file
            if self.database_url.startswith("sqlite:///"):
                db_path = self.database_url.replace("sqlite:///", "")
                shutil.copy2(backup_path, db_path)
                print(f"✅ Database restored from {backup_path}")
                return True
            else:
                print("❌ Restore not supported for this database type")
                return False
                
        except Exception as e:
            print(f"❌ Restore failed: {str(e)}")
            return False


# Global migration manager instance
_migration_manager = None

def get_migration_manager() -> MigrationManager:
    """Get the global migration manager instance."""
    global _migration_manager
    if _migration_manager is None:
        _migration_manager = MigrationManager()
    return _migration_manager

def run_database_migrations():
    """Run all database migrations."""
    migration_manager = get_migration_manager()
    migration_manager.run_all_migrations()

def check_database_health():
    """Check database health."""
    migration_manager = get_migration_manager()
    return migration_manager.check_database_health()
