// src/mastra/index.ts
import 'dotenv/config'; // Loads the .env file variables

import express from 'express';
import { Agent, createTool } from '@mastra/core';
import { LibSQLStore } from '@mastra/libsql';
import { openai } from '@ai-sdk/openai';
import { embed } from 'ai';
import { z } from 'zod';
import { Mastra } from '@mastra/core/mastra';
import { PinoLogger } from '@mastra/loggers';

// --- 1. DEFINE THE SEARCH TOOL ---
const searchTool = createTool({
  id: 'search_berkshire_letters',
  description: 'Searches the Berkshire Hathaway shareholder letters for relevant information on a given query.',
  inputSchema: z.object({
    query: z.string().describe('The search query to find relevant context.'),
  }),
  execute: async ({ input }) => {
    console.log(`Tool executing with query: "${input.query}"`);
    
    // Connect to the database file we created.
    const vectorStore = new LibSQLStore({ url: 'file:mastra.db' });

    // Convert the user's query into an embedding (a vector).
    const { embedding } = await embed({
      model: openai.embedding('text-embedding-3-small'),
      value: input.query,
    });

    // Query the database to find the 5 most relevant document chunks.
    const results = await vectorStore.query('berkshire_hathaway_letters', embedding, { topK: 5 });

    // Format the results into a single string for the agent to use as context.
    const context = results
      .map(result => `Source: ${result.metadata.source}\nContent: ${result.metadata.text}`)
      .join('\n\n---\n\n');
    
    return context;
  },
});


// --- 2. DEFINE THE AI AGENT ---
const financialAnalystAgent = new Agent({
  name: 'FinancialAnalystAgent',
  instructions: `
    You are a knowledgeable financial analyst specializing in Warren Buffett's investment philosophy and Berkshire Hathaway's business strategy.
    Your expertise comes from analyzing years of Berkshire Hathaway annual shareholder letters.
    Always ground your responses in the provided shareholder letter content from the search tool.
    Quote directly from the letters when relevant, with proper citations (e.g., "Source: 2022.pdf").
    If information isn't available in the documents, clearly state this limitation.
  `,
  model: openai('gpt-4o'),
  tools: [searchTool],
});

// --- 3. CONFIGURE THE MASTRA INSTANCE ---
// This part is similar to the original index.ts, but uses our new agent.
export const mastra = new Mastra({
  agents: { financialAnalystAgent },
  storage: new LibSQLStore({
    url: 'file:mastra.db', // Use the same DB for storage and vectors
  }),
  logger: new PinoLogger({
    name: 'Mastra',
    level: 'info',
  }),
});


// --- 4. CREATE AND RUN THE API SERVER ---
const app = express();
app.use(express.json());

app.post('/ask', async (req, res) => {
  const { question } = req.body;

  if (!question) {
    return res.status(400).json({ error: 'Question is required.' });
  }

  console.log(`\nReceived question: "${question}"`);
  
 try {
  // Use streamLegacy and destructure the stream property
  const { stream } = await financialAnalystAgent.streamLegacy(question);

  res.setHeader('Content-Type', 'text/plain; charset=utf-8');
  for await (const chunk of stream) {
    res.write(chunk.delta.content);
  }
  
  res.end();

}catch (error) {
    console.error('Error processing request:', error);
    res.status(500).json({ error: 'Failed to get response from agent.' });
  }
});

const PORT = 3000;
app.listen(PORT, () => {
  console.log(`✅ Server is running! You can now send questions to http://localhost:${PORT}/ask`);
});