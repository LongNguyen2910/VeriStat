"""SearchDocs tool: FTS5 BM25 search over statistical glossary and tables."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from veristat.data.schema import open_readonly
from veristat.tools.base import BaseTool, ToolResult


class SearchDocsTool(BaseTool):
    """Searches statistical table catalog and glossary documentation using SQLite FTS5."""

    name = "search_docs"
    description = (
        "Tìm kiếm định nghĩa chỉ tiêu, ngữ cảnh bảng số liệu và ghi chú địa giới hành chính "
        "bằng chỉ mục toàn văn FTS5 (BM25)."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Từ khóa hoặc câu hỏi cần tra cứu tài liệu.",
            },
            "top_k": {
                "type": "integer",
                "default": 5,
                "description": "Số lượng kết quả cần trả về (1 đến 10).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, db_path: Path | str = "data/processed/veristat.db") -> None:
        self.db_path = Path(db_path)

    def execute(self, **kwargs: Any) -> ToolResult:
        query_str = str(kwargs.get("query") or "").strip()
        raw_top_k = kwargs.get("top_k", 5)
        try:
            top_k = int(raw_top_k) if raw_top_k is not None else 5
        except (TypeError, ValueError):
            top_k = 5
        top_k = max(1, min(top_k, 10))

        if not query_str:
            return ToolResult(
                tool_name=self.name,
                success=False,
                output="",
                error="Search query cannot be empty.",
                error_type="RUNTIME_ERROR",
            )

        if not self.db_path.exists():
            return ToolResult(
                tool_name=self.name,
                success=False,
                output="",
                error=f"Database file not found at {self.db_path}",
                error_type="RUNTIME_ERROR",
            )

        # Sanitize query for FTS5 (remove special FTS5 operators to prevent syntax errors)
        sanitized = re.sub(r'[^\w\s\u00C0-\u1EF9]', ' ', query_str)
        tokens = [t.strip() for t in sanitized.split() if len(t.strip()) > 1]
        if not tokens:
            tokens = [t.strip() for t in sanitized.split() if t.strip()]

        # Construct safe match expression: "token1" OR "token2"
        fts_match_expr = " OR ".join(f'"{t}"' for t in tokens) if tokens else f'"{query_str}"'

        try:
            conn = open_readonly(self.db_path)
            try:
                cursor = conn.cursor()
                sql = """
                    SELECT table_id, title, domain, content, rank
                    FROM docs_glossary
                    WHERE docs_glossary MATCH ?
                    ORDER BY rank
                    LIMIT ?
                """
                rows = cursor.execute(sql, (fts_match_expr, top_k)).fetchall()

                # If no direct FTS match, fallback to LIKE on title and content
                if not rows and tokens:
                    like_clauses = []
                    params: list[Any] = []
                    for t in tokens[:3]:
                        like_clauses.append("(title LIKE ? OR content LIKE ?)")
                        params.extend([f"%{t}%", f"%{t}%"])
                    where_like = " OR ".join(like_clauses)
                    fallback_sql = f"""
                        SELECT table_id, title, domain, content, 0.0 as rank
                        FROM docs_glossary
                        WHERE {where_like}
                        LIMIT ?
                    """
                    params.append(top_k)
                    rows = cursor.execute(fallback_sql, params).fetchall()

                catalog_map: dict[str, dict[str, Any]] = {}
                if rows:
                    t_ids = [str(r[0]) for r in rows]
                    placeholders = ",".join("?" for _ in t_ids)
                    cat_rows = cursor.execute(
                        f"SELECT table_id, sql_table, unit, reporting_period, scope, columns_json "
                        f"FROM tables_catalog WHERE table_id IN ({placeholders})",
                        t_ids,
                    ).fetchall()
                    for t_id, sql_table, unit, period, scope, cols_json in cat_rows:
                        try:
                            cols = json.loads(cols_json) if cols_json else []
                        except Exception:
                            cols = [cols_json] if cols_json else []
                        catalog_map[str(t_id)] = {
                            "sql_table": str(sql_table),
                            "unit": str(unit),
                            "reporting_period": str(period),
                            "scope": str(scope),
                            "columns": cols,
                        }

                # Lookup matching administrative boundary aliases in admin_mapping
                am_terms = [query_str] + [t for t in tokens if len(t) >= 2][:4]
                am_clauses = []
                am_params: list[Any] = []
                for term in am_terms:
                    am_clauses.append(
                        "(raw_name LIKE ? OR canonical_name LIKE ? OR canonical_2026 LIKE ?)"
                    )
                    pat = f"%{term}%"
                    am_params.extend([pat, pat, pat])
                am_rows = []
                if am_clauses:
                    am_sql = (
                        "SELECT raw_name, canonical_name, geo_level, region_name, canonical_2026, change_type "
                        f"FROM admin_mapping WHERE {' OR '.join(am_clauses)} LIMIT 5"
                    )
                    am_rows = cursor.execute(am_sql, am_params).fetchall()
            finally:
                conn.close()
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                output="",
                error=f"FTS Search Error: {e}",
                error_type="RUNTIME_ERROR",
            )

        if not rows and not am_rows:
            return ToolResult(
                tool_name=self.name,
                success=True,
                output=f"Không tìm thấy tài liệu phù hợp cho từ khóa: '{query_str}'.",
                metadata={"results_count": 0, "admin_mapping_matches": 0},
            )

        formatted_items = []
        candidate_tables = []
        for idx, (t_id, title, domain, content, rank) in enumerate(rows, 1):
            t_id_str = str(t_id)
            candidate_tables.append(t_id_str)
            snippet = content[:400] + "..." if len(content) > 400 else content
            cat = catalog_map.get(t_id_str)
            item_lines = [f"### {idx}. Bảng [{t_id_str}] - {title} (Lĩnh vực: {domain})"]
            if cat:
                cols_str = ", ".join(str(c) for c in cat["columns"])
                item_lines.append(
                    f"- **Bảng SQL:** `{cat['sql_table']}` | **Các cột:** {cols_str}"
                )
                item_lines.append(
                    f"- **Đơn vị:** {cat['unit']} | **Kỳ báo cáo:** {cat['reporting_period']} | **Phạm vi:** {cat['scope']}"
                )
            item_lines.append(f"- **Nội dung:** {snippet}\n")
            formatted_items.append("\n".join(item_lines))

        if am_rows:
            am_lines = ["### Ghi chú ánh xạ địa giới (admin_mapping)"]
            for raw_n, canon_n, g_lvl, reg_n, canon_2026, c_type in am_rows:
                am_lines.append(
                    f"- `{raw_n}` -> `{canon_n}` (geo_level={g_lvl}, region={reg_n}, canonical_2026={canon_2026}, type={c_type})"
                )
            formatted_items.append("\n".join(am_lines) + "\n")

        output_md = "\n".join(formatted_items)
        return ToolResult(
            tool_name=self.name,
            success=True,
            output=output_md,
            metadata={
                "results_count": len(rows),
                "candidate_tables": candidate_tables,
                "admin_mapping_matches": len(am_rows),
            },
        )
