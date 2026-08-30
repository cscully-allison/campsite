"""Preprocessing pipeline: batch NL SI extraction over a DataFrame.

Callable from Jupyter:

    from campsite.campsite_lib.preprocessing import PreprocessingPipeline
    pp = PreprocessingPipeline(extractors=["comparator", "conditions"])
    result_df = pp.run(df, output_path=Path("output.csv"))
"""

from pathlib import Path
from typing import Optional

from .nl_extractors import NLExtractor


class PreprocessingPipeline:
    """Run NL SI extractors over a DataFrame of hypotheses.

    Parameters
    ----------
    extractors:
        List of field_ids to extract (e.g. ``["comparator", "qty.type"]``).
        ``None`` (default) runs all extractors.
    text_column:
        Name of the DataFrame column containing hypothesis text.
    """

    def __init__(
        self,
        extractors: Optional[list[str]] = None,
        text_column: str = "hypothesis_text",
    ) -> None:
        self._extractor = NLExtractor(extractors=extractors)
        self.text_column = text_column

    @property
    def field_ids(self) -> list[str]:
        return [ex.field_id for ex in self._extractor.extractors]

    def run(
        self,
        hypotheses_df,            # pd.DataFrame
        output_path: Optional[Path] = None,
    ):
        """Extract SI fields for each row and append them as new columns.

        Returns the augmented DataFrame. Writes CSV to output_path if given.
        """
        import pandas as pd  # imported lazily so the module loads without pandas

        results: list[dict] = []
        for _, row in hypotheses_df.iterrows():
            text = row.get(self.text_column, "")
            try:
                extracted_map = self._extractor.extract_all(str(text))
                row_result = {fid: ev.value for fid, ev in extracted_map.items()}
            except Exception as exc:
                row_result = {fid: None for fid in self.field_ids}
                row_result["_preprocessing_error"] = str(exc)
            results.append(row_result)

        result_df = pd.DataFrame(results)
        output = pd.concat([hypotheses_df.reset_index(drop=True), result_df], axis=1)

        if output_path is not None:
            output.to_csv(output_path, index=False)

        return output

    def run_fields(
        self,
        hypotheses_df,
        fields: list[str],
    ):
        """Run only the specified subset of extractors."""
        scoped = PreprocessingPipeline(
            extractors=fields, text_column=self.text_column
        )
        return scoped.run(hypotheses_df)
