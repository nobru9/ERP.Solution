using Microsoft.ML;
using ERP.Core.Models;
using System;
using Microsoft.ML.Data;
using System.IO;
using System.Linq;

namespace ERP.ML
{

    public class InspectModel
    {
    
        public static void InitializeInspect()
        {
            Console.WriteLine($"WorkingDir: {Environment.CurrentDirectory}");
            Console.WriteLine($"AppBase: {AppContext.BaseDirectory}");

            string[] candidates = { "SalesPredictionModel.zip" };

            string? modelPath = null;
            foreach (var name in candidates)
            {
                var found = Directory.GetFiles(AppContext.BaseDirectory, name, SearchOption.AllDirectories).FirstOrDefault();
                if (found != null) { modelPath = found; break; }

                var up = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
                if (Directory.Exists(up))
                {   
                    found = Directory.GetFiles(up, name, SearchOption.AllDirectories).FirstOrDefault();
                    if (found != null) { modelPath = found; break; }
                }
            }

            if (modelPath == null)
            {
                Console.WriteLine("Modelo não encontrado. Verifique o nome do ficheiro e se foi copiado para o output.");
                return;
            }

            Console.WriteLine($"Carregando modelo em: {modelPath}");

            try
            {
                var mlContext = new MLContext();
                DataViewSchema modelSchema;
                using (var fs = File.OpenRead(modelPath))
                {
                    var model = mlContext.Model.Load(fs, out modelSchema);
                }

                Console.WriteLine("=== Informações do modelo ===");
                foreach (var col in modelSchema)
                {
                    Console.WriteLine($"Coluna: {col.Name}, Tipo: {col.Type}");
                }
                Console.WriteLine("\nModelo carregado com sucesso!");
            }

            catch (Exception ex)
            {
            Console.WriteLine("Erro ao carregar o modelo: " + ex);
            }
        }
    }
}