import importlib.util
import io
import tarfile
import tempfile
import unittest
from pathlib import Path


SPEC = importlib.util.spec_from_file_location("pmc_pipeline_one", Path(__file__).resolve().parents[1] / "1.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class PmcPipelineOneTests(unittest.TestCase):
    def test_numeric_seed_is_pmid_not_pmcid(self):
        row = MODULE.build_seed_rows(["6197"])[0]
        self.assertEqual(row["pmid"], "6197")
        self.assertEqual(row["pmcid"], "")
        self.assertEqual(row["input_type"], "pmid")

    def test_parse_pubmed_xml_extracts_core_ids(self):
        xml = """
        <PubmedArticleSet>
          <PubmedArticle>
            <MedlineCitation><PMID>123</PMID><Article /></MedlineCitation>
            <PubmedData>
              <ArticleIdList>
                <ArticleId IdType="doi">10.1000/ABC.1</ArticleId>
                <ArticleId IdType="pmc">PMC123456</ArticleId>
              </ArticleIdList>
            </PubmedData>
          </PubmedArticle>
        </PubmedArticleSet>
        """
        parsed = MODULE.parse_pubmed_xml(xml)
        self.assertEqual(parsed["123"]["doi"], "10.1000/abc.1")
        self.assertEqual(parsed["123"]["pmcid"], "PMC123456")

    def test_pubmed_resilient_splits_failed_large_batches(self):
        calls = []

        def fake_batch(session, pmids, email, api_key):
            calls.append(tuple(pmids))
            if len(pmids) > 2:
                return {}, "boom"
            return {
                pmid: {"pmid": pmid, "doi": f"10.test/{pmid}", "pmcid": "", "title": "", "year": "", "journal": ""}
                for pmid in pmids
            }, ""

        original = MODULE.pubmed_efetch_batch
        try:
            MODULE.pubmed_efetch_batch = fake_batch
            mapping, error = MODULE.pubmed_efetch_resilient(None, ["1", "2", "3", "4"], "x@y.com", "")
        finally:
            MODULE.pubmed_efetch_batch = original

        self.assertEqual(error, "")
        self.assertEqual(set(mapping), {"1", "2", "3", "4"})
        self.assertGreater(len(calls), 1)

    def test_parse_index_rows(self):
        pmc_id_row = MODULE.parse_pmc_ids_row({"PMID": "12", "PMCID": "PMC34", "DOI": "10.1/ABC"})
        self.assertEqual(pmc_id_row["pmcid"], "PMC34")
        self.assertEqual(pmc_id_row["doi"], "10.1/abc")

        oa_row = MODULE.parse_oa_package_row(
            {"File": "deprecated/oa_package/aa/bb/PMC34.tar.gz", "Accession ID": "PMC34", "PMID": "12", "License": "CC BY", "Retracted": "no"}
        )
        self.assertEqual(oa_row["path"], "deprecated/oa_package/aa/bb/PMC34.tar.gz")
        self.assertEqual(oa_row["retracted"], "false")

        pdf_row = MODULE.parse_pdf_package_row(
            {"File": "deprecated/oa_pdf/aa/bb/file.pdf", "Accession ID": "PMC34", "PMID": "12", "License": "CC BY-NC", "Retracted": "yes"}
        )
        self.assertEqual(pdf_row["pmcid"], "PMC34")
        self.assertEqual(pdf_row["retracted"], "true")

    def test_status_and_license_helpers(self):
        self.assertEqual(MODULE.manifest_status_from_paths(True, False, True), "matched_xml")
        self.assertEqual(MODULE.manifest_status_from_paths(True, True, True), "matched_xml_pdf")
        self.assertEqual(MODULE.manifest_status_from_paths(False, True, True), "matched_pdf_only")
        self.assertEqual(MODULE.manifest_status_from_paths(False, False, False), "no_pmcid")
        self.assertEqual(MODULE.license_group_from_license("CC BY"), "commercial")
        self.assertEqual(MODULE.license_group_from_license("CC BY-NC-SA"), "non_commercial")
        self.assertEqual(MODULE.commercial_use_allowed("pdf", "pmc_oa_noncomm_pdf", "commercial"), "false")
        self.assertEqual(MODULE.commercial_use_allowed("xml_tgz", "pmc_oa_package", "commercial"), "true")

    def test_format_aliases(self):
        self.assertEqual(MODULE.format_aliases("xml,pdf"), {"xml_tgz", "pdf"})
        self.assertEqual(MODULE.format_aliases("xml_tgz"), {"xml_tgz"})

    def test_ftp_deprecated_backend_rewrites_download_paths(self):
        backend = MODULE.FtpDeprecatedBackend()
        self.assertEqual(
            backend.build_download_url("oa_package/aa/bb/PMC1.tar.gz"),
            "https://ftp.ncbi.nlm.nih.gov/pub/pmc/deprecated/oa_package/aa/bb/PMC1.tar.gz",
        )
        self.assertEqual(
            backend.build_download_url("oa_pdf/aa/bb/file.pdf"),
            "https://ftp.ncbi.nlm.nih.gov/pub/pmc/deprecated/oa_pdf/aa/bb/file.pdf",
        )

    def test_validate_and_extract_tgz(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tgz_path = tmp / "sample.tar.gz"
            with tarfile.open(tgz_path, "w:gz") as archive:
                payload = b"<article>ok</article>"
                info = tarfile.TarInfo(name="article.nxml")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

            valid, error = MODULE.validate_tgz(tgz_path)
            self.assertTrue(valid)
            self.assertEqual(error, "")

            extracted = MODULE.extract_xml_from_tgz(
                tgz_path,
                {"record_id": "rec_1", "pmid": "1", "pmcid": "PMC1"},
                tmp,
            )
            self.assertEqual(len(extracted), 1)
            self.assertTrue(Path(extracted[0]).exists())

    def test_dry_run_download_does_not_write_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            class Args:
                download_formats = "xml,pdf"
                include_retracted = False
                overwrite = False
                dry_run_download = True
                download_dir_path = Path(tmpdir)

            patch, log = MODULE.download_one(
                {
                    "target_id": "t1",
                    "record_id": "rec_1",
                    "pmid": "1",
                    "pmcid": "PMC1",
                    "doi": "10.test/1",
                    "format": "pdf",
                    "source": "pmc_oa_noncomm_pdf",
                    "path": "deprecated/oa_pdf/x.pdf",
                    "url": "https://example.org/x.pdf",
                    "retracted": "false",
                    "download_status": "",
                },
                Args(),
            )
            self.assertEqual(patch["download_status"], "dry_run")
            self.assertEqual(log["download_status"], "dry_run")


if __name__ == "__main__":
    unittest.main()
