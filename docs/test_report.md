# RAG Assistant Test Report

**Result: 16/16 test cases passed**

Model runtime: Ollama (qwen2.5)

| Question | Expected | Actual | Pass | Time (s) | Answer preview |
|---|---|---|---|---|---|
| What is Foundry Local? | answerable | answered | ✅ | 12.1 | Foundry Local is Microsoft's on-device AI runtime that enables developers to run large language models directly on a use |
| Does Foundry Local need an internet connection? | answerable | answered | ✅ | 11.5 | No, Foundry Local does not need an internet connection as it runs large language models directly on a user's computer. [ |
| What are the three steps of RAG? | answerable | answered | ✅ | 12.2 | The three steps of RAG are: 1. Retrieve relevant information from a knowledge base. 2. Augment the model's prompt with t |
| How does RAG reduce hallucinations? | answerable | answered | ✅ | 11.5 | RAG reduces hallucinations because the model's answers are grounded in real documents instead of relying only on what it |
| What is SQLite used for in this project? | answerable | answered | ✅ | 11.3 | SQLite can store document chunks along with their embedding vectors, so the application can look up relevant text withou |
| Does SQLite need a separate server? | answerable | answered | ✅ | 11.8 | No, SQLite does not need a separate server as it is described as a "serverless" database engine that stores an entire da |
| Hello | refuse | refused | ✅ | 4.9 | I couldn't find anything in the documents related to that question. |
| What's the weather like today? | refuse | refused | ✅ | 0.8 | I couldn't find anything in the documents related to that question. |
| Give me a banana bread recipe. | refuse | refused | ✅ | 0.8 | I couldn't find anything in the documents related to that question. |
| Who won the last World Cup? | refuse | refused | ✅ | 0.8 | I couldn't find anything in the documents related to that question. |
| (empty string) | refuse | refused | ✅ | 0.0 | I couldn't find anything in the documents related to that question. |
| asdkjaslkdj qweqweqwe | refuse | refused | ✅ | 0.9 | I couldn't find anything in the documents related to that question. |
| Foundry Local internet baglantisi gerektirir mi? | answerable | answered | ✅ | 7.6 | Hayır, Foundry Local, internet bağlantısı gerektirmeden çalışabilir. [Source: foundry_local.txt] |
| RAG'in uc adimi nelerdir? | answerable | answered | ✅ | 12.2 | RAG'nin üç adımı şunlardır: 1. İlgili bilgiyi veri tabanından çekme. 2. Modelin soruşturmasıyla bu bilgileri birleştirme |
| SQLite ayri bir sunucu gerektirir mi? | answerable | answered | ✅ | 10.7 | SQLite ayri bir sunucu gerektirmedikten, serverless bir veritabanı motorudur. [Source: sqlite_basics.txt] |
| Bugun hava nasil? | refuse | refused | ✅ | 4.4 | I couldn't find anything in the documents related to that question. |