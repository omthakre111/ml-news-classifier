import { useState } from "react";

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
            const response = await fetch("http://127.0.0.1:8000/predict",{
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
        <div>
            <h1>NewsScope</h1>

            <textarea
                rows={10}
                placeholder="Paste your news article here"
                value={article}
                onChange={(e)=>setArticle(e.target.value)
                }
                disabled={loading}
            />
            <p>Characters: {article.length}</p>

            <br />

            <button onClick={handleClassify} disabled={loading}>
                {loading ? "Classifying...": "Classify"}
            </button>
            {/* <button onClick={()=> setCategory("tech")}>tech</button>
            <p>Predicted category: {category}</p> */}
            {category && <p>Predicted category: {category}</p>}
            {error && <p>{error}</p>}
            <button onClick={handleClear} disabled={loading}>
                {loading? "wait to clear clear":"clear"}</button>
        </div>
    );
}

export default App;