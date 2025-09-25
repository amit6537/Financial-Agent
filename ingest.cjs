// server/ingest.js
const { MDocument } = require("@mastra/rag");
const { LibSQLStore } = require("@mastra/libsql"); // Using LibSQLStore
const { embedMany } = require("ai");
const { openai } = require("@ai-sdk/openai");
const fs = require("fs/promises");
const path = require("path");
const pdf = require("pdf-parse");

require('dotenv').config();

const DATA_PATH = path.join(process.cwd(), "data");
const INDEX_NAME = "berkshire_hathaway_letters";

async function main() {
  try {
    // 1. Initialize the connection to your LibSQL database.
    // We'll store the data in a file so it persists.
    const vectorStore = new LibSQLStore({
      url: "file:mastra.db", // This will create a 'mastra.db' file
    });
    console.log("Successfully connected to LibSQL database.");

    const files = await fs.readdir(DATA_PATH);
    const pdfFiles = files.filter((file) => file.endsWith(".pdf"));
    console.log(`Found ${pdfFiles.length} PDF files to process.`);

    for (const file of pdfFiles) {
      console.log(`\nProcessing file: ${file}...`);
      const filePath = path.join(DATA_PATH, file);
      const fileBuffer = await fs.readFile(filePath);

      const pdfData = await pdf(fileBuffer);
      const doc = MDocument.fromText(pdfData.text, { source: file });

      const chunks = await doc.chunk({
        strategy: "recursive",
        size: 1024,
        overlap: 100,
      });
      console.log(` -> Split document into ${chunks.length} chunks.`);

      const { embeddings } = await embedMany({
        values: chunks.map((chunk) => chunk.text),
        model: openai.embedding("text-embedding-3-small"),
      });
      console.log(` -> Generated embeddings for all chunks.`);

      // 2. Store the chunks and their embeddings in the vector database.
      await vectorStore.upsert(
        INDEX_NAME,
        embeddings,
        chunks.map((chunk) => chunk.metadata)
      );
      console.log(` -> Stored chunks and embeddings in the '${INDEX_NAME}' index.`);
    }

    console.log("\n✅ Ingestion complete! A 'mastra.db' file has been created with your data.");

  } catch (error) {
    console.error("\n An error occurred during ingestion:", error);
  }
}

main();