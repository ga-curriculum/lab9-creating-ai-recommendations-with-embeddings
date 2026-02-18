#Creating AI Recommendations with Embeddings

## Learning Objectives

By the end of this lab, you will:

* Understand what embeddings are and how they power recommendations
* Generate embeddings using the OpenAI API
* Store and compare embeddings using vector similarity
* Build a simple personalized recommendation feature
* Integrate embeddings into a web-ready backend workflow

---

## Concept Overview

### What Are Embeddings?

Embeddings convert text into high-dimensional numerical vectors.
Similar concepts = similar vectors = small distance between them.

Example:

* “JavaScript tutorial”
* “Frontend web development course”

These would produce similar embeddings and rank closely using similarity scoring.

### How Recommendations Work

1. Convert all content into embeddings
2. Convert user input (query or profile) into embedding
3. Compute similarity between user vector and content vectors
4. Return the most similar items

---

## Lab Setup

### Step 1: Initialize Project

```bash
mkdir ai-recommendation-lab
cd ai-recommendation-lab
npm init -y
npm install openai langchain dotenv
```

Create `.env` file:

```
OPENAI_API_KEY=your_api_key_here
```

---

## Starter Dataset

Create `content.js`:

```js
export const articles = [
  { id: 1, title: "Intro to JavaScript", category: "programming" },
  { id: 2, title: "Advanced CSS Layouts", category: "frontend" },
  { id: 3, title: "Getting Started with Machine Learning", category: "ai" },
  { id: 4, title: "Building REST APIs with Node.js", category: "backend" },
  { id: 5, title: "Understanding Neural Networks", category: "ai" }
];
```

---

## Part 1: Generate Embeddings

Create `embed.js`:

```js
import dotenv from "dotenv";
import OpenAI from "openai";
import { articles } from "./content.js";

dotenv.config();

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY
});

async function generateEmbeddings() {
  for (const article of articles) {
    const response = await openai.embeddings.create({
      model: "text-embedding-3-small",
      input: article.title
    });

    article.embedding = response.data[0].embedding;
  }

  console.log("Embeddings generated!");
  return articles;
}

generateEmbeddings();
```

Run:

```bash
node embed.js
```

---

## Part 2: Build Similarity Function

Create `similarity.js`:

```js
export function cosineSimilarity(vecA, vecB) {
  const dot = vecA.reduce((sum, val, i) => sum + val * vecB[i], 0);
  const magA = Math.sqrt(vecA.reduce((sum, val) => sum + val * val, 0));
  const magB = Math.sqrt(vecB.reduce((sum, val) => sum + val * val, 0));
  return dot / (magA * magB);
}
```

---

## Part 3: Create Recommendation Engine

Create `recommend.js`:

```js
import dotenv from "dotenv";
import OpenAI from "openai";
import { articles } from "./content.js";
import { cosineSimilarity } from "./similarity.js";

dotenv.config();

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY
});

async function recommend(userInterest) {
  // Embed user input
  const userEmbeddingResponse = await openai.embeddings.create({
    model: "text-embedding-3-small",
    input: userInterest
  });

  const userEmbedding = userEmbeddingResponse.data[0].embedding;

  // Compare similarity
  const scored = articles.map(article => {
    const score = cosineSimilarity(userEmbedding, article.embedding);
    return { ...article, score };
  });

  scored.sort((a, b) => b.score - a.score);

  return scored.slice(0, 3);
}

// Example
recommend("I want to learn about AI and neural networks")
  .then(results => console.log(results));
```

---

## Part 4: Using LangChain for Cleaner Integration

Example using LangChain embeddings wrapper:

```js
import { OpenAIEmbeddings } from "langchain/embeddings/openai";

const embeddings = new OpenAIEmbeddings({
  openAIApiKey: process.env.OPENAI_API_KEY
});

const vector = await embeddings.embedQuery("machine learning basics");
```

Students can refactor the recommendation engine to use this abstraction instead of raw API calls.

---

## Deliverables

By the end of the lab, students should submit:

* Working recommendation script
* Screenshot of recommendation results
* Short explanation (3–5 sentences):

  * How embeddings work
  * How similarity determines recommendations

---

## Discussion Questions

1. Why are embeddings better than keyword matching?
2. How could this scale to thousands of articles?
3. What would change if we added user behavior tracking?
4. How do companies like Netflix or Amazon expand this approach?
