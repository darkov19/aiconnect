// A provider that answers in one piece calls onStart and returns its full text without calling onText, as
// toolLoop.ts already accounts for. Every streamed wire protocol reads askWallet, so its text must stream out
// through OpenAI Chat Completions, OpenAI Responses, Anthropic Messages and Gemini alike.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import Anthropic from '@anthropic-ai/sdk';
import { GoogleGenAI } from '@google/genai';
import OpenAI from 'openai';
import type { ChatResponse, ProviderSession } from '../types.ts';
import { askWallet } from './walletAnswer.ts';
import { createWalletFetch } from './walletFetch.ts';

const ANSWERING = { providerName: 'Claude', model: 'claude-sonnet-5-5' };
const USAGE = { inputTokens: 12, outputTokens: 5, cachedInputTokens: 2 };

function wholeSession(replies: ChatResponse[]): ProviderSession {
  return {
    providerId: 'aiwallet',
    model: '',
    chat: async (request) => {
      request.onStart?.(ANSWERING);
      return replies.shift()!;
    },
  };
}

function wholeFetch(...replies: ChatResponse[]) {
  const session = wholeSession(replies);
  return createWalletFetch(async () => ({ status: 'connected', providerName: 'Claude', session }));
}

function textResponse(content: string, toolCalls?: ChatResponse['message']['toolCalls']): ChatResponse {
  return {
    message: { role: 'assistant', content, ...(toolCalls?.length ? { toolCalls } : {}) },
    finishReason: toolCalls?.length ? 'toolCalls' : 'stop',
    model: 'claude-sonnet-5-5',
    usage: USAGE,
  };
}

test('askWallet yields the response text when a provider answers in one piece without calling onText', async () => {
  const answer = askWallet(wholeSession([textResponse('Piranesi is a calm book.')]), {
    messages: [{ role: 'user', content: 'A calm book' }],
  });
  await answer.started;
  const chunks: string[] = [];
  for await (const delta of answer.texts()) {
    chunks.push(delta);
  }
  assert.deepEqual(chunks, ['Piranesi is a calm book.']);
  assert.equal((await answer.result).message.content, 'Piranesi is a calm book.');
});

test('askWallet does not duplicate text when onText already streamed it', async () => {
  const session: ProviderSession = {
    providerId: 'aiwallet',
    model: '',
    chat: async (request) => {
      request.onStart?.(ANSWERING);
      request.onText?.('Piranesi ');
      request.onText?.('is calm.');
      return textResponse('Piranesi is calm.');
    },
  };
  const answer = askWallet(session, { messages: [{ role: 'user', content: 'A calm book' }] });
  await answer.started;
  const chunks: string[] = [];
  for await (const delta of answer.texts()) {
    chunks.push(delta);
  }
  assert.deepEqual(chunks, ['Piranesi ', 'is calm.']);
});

test('OpenAI chat completions stream yields the text of a whole-answer provider', async () => {
  const client = new OpenAI({
    apiKey: 'aiwallet', fetch: wholeFetch(textResponse('Piranesi is a calm book.')), maxRetries: 0,
  });
  const stream = await client.chat.completions.create({
    model: 'x', stream: true, messages: [{ role: 'user', content: 'A calm book' }],
  });
  let text = '';
  for await (const chunk of stream) {
    text += chunk.choices[0]?.delta?.content ?? '';
  }
  assert.equal(text, 'Piranesi is a calm book.');
});

test('OpenAI Responses stream yields text, keeps tool call indices aligned and records item_reference', async () => {
  const call = { id: 'call_1', name: 'search', arguments: { q: 'calm' } };
  const walletFetch = wholeFetch(
    textResponse('Checking the catalogue.', [call]),
    textResponse('Found Piranesi.'),
  );
  const client = new OpenAI({ apiKey: 'aiwallet', fetch: walletFetch, maxRetries: 0 });
  const stream = await client.responses.create({
    model: 'x', stream: true, input: 'A calm book',
    tools: [{
      type: 'function',
      name: 'search',
      parameters: { type: 'object', properties: { q: { type: 'string' } } },
    }],
  });
  let streamed = '';
  let messageId = '';
  let toolIndex = -1;
  for await (const event of stream) {
    if (event.type === 'response.output_text.delta') {
      streamed += event.delta;
    }
    if (event.type === 'response.output_item.done' && event.item.type === 'message') {
      messageId = event.item.id;
    }
    if (event.type === 'response.output_item.done' && event.item.type === 'function_call') {
      toolIndex = event.output_index;
    }
  }
  assert.equal(streamed, 'Checking the catalogue.');
  assert.ok(messageId.startsWith('msg_'));
  assert.equal(toolIndex, 1);

  // A follow-up referencing the streamed message id succeeds instead of returning 400.
  const followUp = await client.responses.create({
    model: 'x',
    input: [
      { role: 'user', content: 'A calm book' },
      { type: 'item_reference', id: messageId },
      { role: 'user', content: 'Another?' },
    ],
  });
  assert.equal(followUp.output_text, 'Found Piranesi.');
});

test('Anthropic Messages stream yields the text of a whole-answer provider', async () => {
  const client = new Anthropic({
    apiKey: 'aiwallet', fetch: wholeFetch(textResponse('Piranesi is a calm book.')), maxRetries: 0,
  });
  const stream = client.messages.stream({
    model: 'x', max_tokens: 100, messages: [{ role: 'user', content: 'A calm book' }],
  });
  let text = '';
  stream.on('text', (delta) => {
    text += delta;
  });
  await stream.finalMessage();
  assert.equal(text, 'Piranesi is a calm book.');
});

test('Gemini streamGenerateContent yields the text of a whole-answer provider', async () => {
  const walletFetch = wholeFetch(textResponse('Piranesi is a calm book.'));
  const previous = globalThis.fetch;
  globalThis.fetch = walletFetch as typeof fetch;
  try {
    const ai = new GoogleGenAI({ apiKey: 'aiwallet' });
    const stream = await ai.models.generateContentStream({ model: 'gemini-3.5-flash', contents: 'A calm book' });
    let text = '';
    for await (const chunk of stream) {
      text += chunk.text ?? '';
    }
    assert.equal(text, 'Piranesi is a calm book.');
  } finally {
    globalThis.fetch = previous;
  }
});
