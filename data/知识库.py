from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os

def build_vectorstore_from_json(json_path, save_path="faiss_index"):
    # 加载 JSON 文档，jq_schema 根据你的 JSON 格式调整
    loader = JSONLoader(
        file_path=json_path,
        jq_schema='.[].input, .[].output, .[].instruction',  # 这里提取3个字段，你可根据实际调整
        text_content=False
    )
    docs = loader.load()

    # 递归字符分割，保证每个 chunk 长度合理
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)

    # 加载 embedding 模型，使用你本地的 bge_small_zh
    embedder = HuggingFaceEmbeddings(
        model_name=r"D:/PY/code/py/循环神经网络/03 文本向量化/bge_small_zh",
        encode_kwargs={"normalize_embeddings": True}
    )

    # 创建向量存储索引
    vectorstore = FAISS.from_documents(splits, embedder)

    # 保存索引和文本
    os.makedirs(save_path, exist_ok=True)
    vectorstore.save_local(save_path)

    print(f"向量库构建完成，已保存到 {save_path}")

if __name__ == "__main__":
    json_path = r"Psychology-10K-ZH.json"  # 你的 JSON 文件路径
    build_vectorstore_from_json(json_path)
