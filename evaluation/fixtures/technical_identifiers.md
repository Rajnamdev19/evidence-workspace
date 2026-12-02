# Evaluation-only troubleshooting identifiers

The identifiers in this synthetic reference are invented solely for retrieval evaluation. They are not product error codes. Use the exact identifier to find its definition, then answer only with facts stated in that definition.

## DOCX-EMPTY-001
The DOCX reader opened a structurally valid document, but extraction returned no readable paragraph or table text. The identifier means the document content was empty or unsupported by text extraction; it does not mean the DOCX container could not be opened. Check that the file contains actual text and is not only an image. This reader does not run OCR, so do not describe the condition as an OCR failure. A manually verifiable answer is: no readable paragraph or table text was extracted from a structurally valid DOCX.

## EMBED-429
The embedding service rejected a request because its rate limit was reached. The identifier indicates provider throttling, not malformed document text and not an invalid API credential. Wait until the provider's retry window has elapsed before submitting another embedding request. Do not repeatedly resubmit during the rate-limit window. A manually verifiable answer is: wait for the retry window; the document itself is not identified as malformed.

## INDEX-META-007
A retrieved passage is missing the source identity metadata needed for reliable provenance. The identifier means the text may be searchable but its originating filename or page cannot be verified from the available metadata. Do not present an unknown filename or page as a verified citation. Re-ingest the document with source and page metadata before relying on its citation. A manually verifiable answer is: restore source and page metadata by re-ingesting before treating the citation as traceable.
