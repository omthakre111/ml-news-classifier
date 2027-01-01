



import { useState } from "react";
import "./App.css";
const API_URL = import.meta.env.VITE_API_URL;

function App() {
    const [category, setCategory] = useState("");
    const [article,setArticle]=useState("");
    const [error,setError]=useState("");
    const [loading,setLoading]=useState(false);


    // function handleClassify() {
    //   const text = article.trim();
    //   setError("");
    //   setCategory("");
    //   if(text===""){
    //     setError("Please enter a news article.");
    //     return;
    //   }
      
    //   setCategory("sport");
    // }
    async function handleClassify(){
        const text = article.trim();
        setError("");
        setCategory("")
        if(text===""){
            setError("Please enter a news article.");
            return;
        }
        setLoading(true);
        try{
            const response = await fetch(`${API_URL}/predict`, {
            method:"POST",
            headers:{
                "Content-Type":"application/json"
            },
            body:JSON.stringify({
                text:text
            })
        });
        if (!response.ok){
            throw new Error("Perdiciton failed");
        }
        const data= await response.json();
        setCategory(data.category);
        }
        catch (err){
        setError(err.message);
    }finally{
        setLoading(false);
    }

        

    }
    function handleClear(){
      setError("");
      setArticle("");
      setCategory("");

    }

    return (
        <div className="container">
            <h1>NewsScope</h1>
            <p className="subtitle">
            Machine Learning News Article Classifier
            </p>

            <textarea
                rows={10}
                placeholder="Paste your news article here"
                value={article}
                onChange={(e)=>setArticle(e.target.value)
                }
                disabled={loading}
            />
            <p className="character-count">Characters: {article.length}</p>

            <br />
            <div className="button-group">
            <button className="button primary-button" onClick={handleClassify} disabled={loading}>
                {loading ? "Classifying...": "Classify"}
            </button>
            {/* <button onClick={()=> setCategory("tech")}>tech</button>
            <p>Predicted category: {category}</p> */}
            
            <button className="button secondary-button" onClick={handleClear} disabled={loading}>
                {loading? "wait to clear clear":"clear"}</button></div>
                {category && (
    <div className="result">
        <p>Predicted category</p>
        <span className={'category-badge ${category}'}>
            {category}
        </span>
    </div>
)}
            {error && <p className="error">{error}</p>}
        </div>
    );
}

export default App;