using Microsoft.ML;
using ERP.Core.Models;
using System;
using Microsoft.ML.Data;
using System.IO;
using System.Linq;
using System.Collections.Generic;

namespace ERP.ML
{
    public class SalesInput
    {
        public float Price {get; set;}
        public float Stock {get; set;}
        public float MarketingScore {get; set;}
    }

    public class SalesOutput
    {
        [ColumnName("Score")]
        public float Score {get; set;}
    }

    public class PredictModel
    {
        public static void InitializePredict()
        {
            Console.WriteLine("=== Iniciando predição de vendas ===");
            Console.WriteLine($"WorkingDir: {Environment.CurrentDirectory}");
            Console.WriteLine($"AppBase: {AppContext.BaseDirectory}");

            string[] candidates = {"SalesPredictionModel.zip"};
            string? modelPath = null;

            foreach (var name in candidates)
            {
                var found = Directory.GetFiles(AppContext.BaseDirectory, name, SearchOption.AllDirectories).FirstOrDefault();
                if (found != null) { modelPath = found; break; }
                
                var up = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
                if (Directory.Exists(up))
                {
                    found = Directory.GetFiles(up, name, SearchOption.AllDirectories).FirstOrDefault();
                    if (found != null) {modelPath = found; break;}
                }
            }

            if (modelPath == null)
            {
                Console.WriteLine("Erro: Modelo não encontrado. Verifique o arquivo .zip e se foi copiado para o output.");
                return;
            }

            Console.WriteLine($"Carregando modelo em: {modelPath}\n");

            try
            {
                var mlContext = new MLContext();
                DataViewSchema modelSchema;
                ITransformer mlModel;

                using (var fs = File.OpenRead(modelPath))
                {
                    mlModel = mlContext.Model.Load(fs, out modelSchema);
                }

                Console.WriteLine("=== Predições (Exemplos) ===\n");

                PredictSingle(mlContext, mlModel);

                Console.WriteLine("\n");
                PredictBatch(mlContext, mlModel);

                Console.WriteLine("\n\nModelo carregado e predições concluídas com sucesso!");
            }

            catch (Exception ex)
            {
                Console.WriteLine($"Erro ao carregar/prever no modelo: {ex.Message}");
            }

        }

        private static void PredictSingle(MLContext mlContext, ITransformer mlModel)
        {
            Console.WriteLine("--- Predição Única ---");
            var engine = mlContext.Model.CreatePredictionEngine<SalesInput, SalesOutput>(mlModel);

            var sample = new SalesInput
            {
                Price = 100f,
                Stock = 50f,
                MarketingScore = 8f
            };

            var prediction = engine.Predict(sample);

            Console.WriteLine($"Entrada: Price={sample.Price}, Stock={sample.Stock}, MarketingScore={sample.MarketingScore}");
            Console.WriteLine($"Predição de vendas (Score): {prediction.Score:F2}\n");
        }

        private static void PredictBatch(MLContext mlContext, ITransformer mlModel)
        {
            Console.WriteLine("--- Predição em Lote ---");

            var samples = new List<SalesInput>
            {
                new SalesInput { Price = 50f, Stock = 100f, MarketingScore = 5f },
                new SalesInput { Price = 150f, Stock = 20f, MarketingScore = 9f },
                new SalesInput { Price = 75f, Stock = 60f, MarketingScore = 6f }

            };

            var data = mlContext.Data.LoadFromEnumerable(samples);
            var predictions = mlModel.Transform(data);
            var results = mlContext.Data.CreateEnumerable<SalesOutput>(predictions, reuseRowObject: false).ToList();

            for (int i = 0; i < samples.Count; i++)
            {
                Console.WriteLine($"[{i+1}] Entrada: Price={samples[i].Price}, Stock={samples[i].Stock}, MarketingScore={samples[i].MarketingScore} => Predição: {results[i].Score:F2}");    
            }
        }
    }
}