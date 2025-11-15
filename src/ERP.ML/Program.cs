using System;
using ERP.Core.Models;
using Microsoft.ML;
using System.Linq;
using System.IO;

namespace ERP.ML
{
    public class Program
    { 
        public static void Main(string[] args)
        {

            if (args.Length == 0)
            {
                Console.WriteLine("Por favor, especifique uma ação em: cd src/ERP.ML e execute dotnet run com algum comando 'train' 'inspect ou 'predict'");
                return;
            }

            switch (args[0].ToLowerInvariant())
            {
                case "train":
                    TrainModel.InitializeTrain();
                    break;

                case "inspect":
                    InspectModel.InitializeInspect();
                    break;

                case "predict":
                    PredictModel.InitializePredict();
                    break;

                default:
                    Console.WriteLine("Ação desconhecida. Use 'train', 'inspect' ou 'predict'.");
                    break;
            }
        }
    }
}